"""vLLM full-model CPU packing and level-2 Engine rotation."""

from __future__ import annotations

import gc
import os
import time
from multiprocessing.shared_memory import SharedMemory

import numpy as np
import ray
import torch

from verl.workers.rollout.replica import RolloutMode
from verl.workers.rollout.vllm_rollout.utils import vLLMColocateWorkerExtension
from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer

PACKED_CPU_IMAGE_KEY = "__packed_cpu_image__"


def is_packed_cpu_image(weights) -> bool:
    return isinstance(weights, dict) and weights.get(PACKED_CPU_IMAGE_KEY) is True


def pack_cpu_weights(tensors) -> dict:
    """Pack a stream or mapping of CPU/GPU tensors into one zero-copy Ray plasma buffer."""
    items = tensors.items() if isinstance(tensors, dict) else tensors
    staged: list[tuple[str, torch.Tensor]] = []
    metadata = []
    offset = 0
    for name, tensor in items:
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"Weight {name!r} must be a tensor")
        if tensor.layout != torch.strided or tensor.is_quantized or tensor.numel() == 0:
            raise ValueError(f"Weight {name!r} must be a nonempty dense unquantized tensor")
        cpu_tensor = tensor.detach().to(device="cpu", copy=tensor.device.type != "cpu").contiguous()
        alignment = cpu_tensor.element_size()
        offset = (offset + alignment - 1) // alignment * alignment
        metadata.append(
            (name, str(cpu_tensor.dtype).removeprefix("torch."), list(cpu_tensor.shape), offset, cpu_tensor.numel())
        )
        staged.append((name, cpu_tensor))
        offset += cpu_tensor.nbytes
    if not metadata or offset <= 0:
        raise ValueError("A full-model CPU image cannot be empty")
    blob = np.empty(offset, dtype=np.uint8)
    target = torch.from_numpy(blob)
    for (_, cpu_tensor), (_, _, _, start, _) in zip(staged, metadata, strict=True):
        target[start : start + cpu_tensor.nbytes].copy_(cpu_tensor.view(-1).view(torch.uint8))
    staged.clear()
    return {
        PACKED_CPU_IMAGE_KEY: True,
        "size": offset,
        "metadata": metadata,
        "buffer_ref": ray.put(blob),
    }


def _cpu_image_metadata(weights: dict[str, torch.Tensor]):
    if not weights:
        raise ValueError("A full-model CPU image cannot be empty")
    metadata = []
    offset = 0
    for name, tensor in weights.items():
        if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu":
            raise ValueError(f"Weight {name!r} must be a CPU tensor")
        if tensor.layout != torch.strided or tensor.is_quantized or tensor.numel() == 0:
            raise ValueError(f"Weight {name!r} must be a nonempty dense unquantized tensor")
        alignment = tensor.element_size()
        offset = (offset + alignment - 1) // alignment * alignment
        metadata.append((name, str(tensor.dtype).removeprefix("torch."), list(tensor.shape), offset, tensor.numel()))
        offset += tensor.nbytes
    return offset, metadata


class DualEngineWorkerExtension(vLLMColocateWorkerExtension):
    def prepare_cpu_image_shm(self, task: str, step: int, name: str, metadata: list):
        memory = SharedMemory(name=name)
        weights = {}
        try:
            for key, dtype, shape, offset, count in metadata:
                weights[key] = torch.frombuffer(
                    memory.buf, dtype=getattr(torch, dtype), count=count, offset=offset
                ).reshape(shape)
            return self.prepare_cpu_image(task, step, weights)
        finally:
            weights.clear()
            memory.close()

    def ensure_dual_pinned_storage(self):
        handles = getattr(self, "_device_param_handles", None)
        if handles is None:
            handles = {name: param.data for name, param in self.model_runner.model.named_parameters()}
            if any(tensor.device.type == "cuda" for tensor in handles.values()):
                self._device_param_handles = handles
        DualEngineWorkerExtension._get_dual_pinned_storage(self, handles)
        return {"parameters": len(handles)}

    def offload_standby_to_cpu(self):
        """Move standby Engine parameters, buffers, and non-CuMem scratch tensors to CPU."""
        from vllm.device_allocator import get_mem_allocator_instance

        model = self.model_runner.model
        params = dict(model.named_parameters())
        handles = getattr(self, "_device_param_handles", None)
        if handles is None:
            handles = {name: param.data for name, param in params.items()}
            self._device_param_handles = handles
        cpu_storage = DualEngineWorkerExtension._get_dual_pinned_storage(self, handles)
        for name, param in params.items():
            param.data = cpu_storage[name]

        # Reuse CPU buffers captured by Worker.sleep before CuMem unmapping
        # (or copy non-CuMem buffers directly) and rebind model buffers onto CPU.
        allocator = get_mem_allocator_instance()
        cumem_ranges = [(ptr, ptr + data.handle[1]) for ptr, data in allocator.pointer_to_data.items()]
        param_ptrs = {tensor.data_ptr() for tensor in handles.values()}

        def _is_cumem_ptr(ptr: int) -> bool:
            return ptr in param_ptrs or any(lo <= ptr < hi for lo, hi in cumem_ranges)

        buf_handles = getattr(self, "_device_buffer_handles", None)
        if buf_handles is None:
            buf_handles = {name: buf.data for name, buf in model.named_buffers()}
            self._device_buffer_handles = buf_handles
        saved_buffers = getattr(self, "_sleep_saved_buffers", None) or {}
        offloaded_buffers = getattr(self, "_offloaded_model_buffers", None) or {}
        for name, buf in model.named_buffers():
            if buf.device.type != "cpu":
                target_device = buf_handles[name].device
                if name in saved_buffers:
                    cpu_buf = saved_buffers[name]
                elif not _is_cumem_ptr(buf.data_ptr()):
                    cpu_buf = buf.detach().to("cpu", copy=True)
                else:
                    cpu_buf = torch.zeros(buf.shape, dtype=buf.dtype, device="cpu")
                offloaded_buffers[name] = (target_device, cpu_buf)
                buf.data = cpu_buf
        if hasattr(self, "_sleep_saved_buffers"):
            self._sleep_saved_buffers = {}
        self._offloaded_model_buffers = offloaded_buffers

        # Offload non-CuMem persistent GPU scratch storages on model_runner to CPU.

        candidate_tensors: list[torch.Tensor] = []
        visited_objs: set[int] = {id(model), id(getattr(self.model_runner, "vllm_config", None))}

        def _collect_tensors(obj, depth: int = 0) -> None:
            if obj is None or depth > 3 or id(obj) in visited_objs:
                return
            if isinstance(obj, torch.Tensor):
                if obj.device.type == "cuda":
                    candidate_tensors.append(obj)
                return
            if isinstance(obj, (str, bytes, int, float, bool, torch.nn.Module)):
                return
            visited_objs.add(id(obj))
            if isinstance(obj, dict):
                for v in obj.values():
                    _collect_tensors(v, depth + 1)
            elif isinstance(obj, (list, tuple)):
                for v in obj:
                    _collect_tensors(v, depth + 1)
            elif hasattr(obj, "__dict__"):
                for k, v in obj.__dict__.items():
                    if k in ("model", "vllm_config", "mm_registry") or k.endswith("_config"):
                        continue
                    _collect_tensors(v, depth + 1)

        _collect_tensors(self.model_runner, 0)

        seen_storages: set[int] = set()
        offloaded_storages = list(getattr(self, "_offloaded_runner_storages", ()))
        for tensor in candidate_tensors:
            st = tensor.untyped_storage()
            nbytes = st.nbytes()
            if nbytes <= 0 or st.device.type != "cuda" or not st.resizable():
                continue
            st_ptr = st.data_ptr()
            if st_ptr in seen_storages or _is_cumem_ptr(st_ptr) or _is_cumem_ptr(tensor.data_ptr()):
                continue
            seen_storages.add(st_ptr)
            raw_gpu = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(st)
            cpu_backup = raw_gpu.to("cpu", copy=True)
            del raw_gpu
            st.resize_(0)
            offloaded_storages.append((st, tensor.device, nbytes, cpu_backup))
        self._offloaded_runner_storages = offloaded_storages
        self._standby_cpu_offloaded = True

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
                torch._C._cuda_clearCublasWorkspaces()
            gc.collect()
            torch.cuda.empty_cache()
        return {
            "standby_on_cpu": True,
            "offloaded_parameters": len(params),
            "offloaded_buffers": len(offloaded_buffers),
            "offloaded_runner_bytes": sum(nb for _, _, nb, _ in offloaded_storages),
            "allocated_bytes_after_offload": torch.cuda.memory_allocated() if torch.cuda.is_available() else 0,
        }

    def restore_standby_from_cpu(self):
        """Reattach remapped GPU parameter handles and restore CPU-offloaded buffers."""
        if not getattr(self, "_standby_cpu_offloaded", False):
            return
        model = self.model_runner.model
        handles = getattr(self, "_device_param_handles", None)
        if handles is not None:
            for name, param in model.named_parameters():
                if name in handles:
                    param.data = handles[name]
        buf_handles = getattr(self, "_device_buffer_handles", None) or {}
        offloaded_buffers = getattr(self, "_offloaded_model_buffers", None) or {}
        if offloaded_buffers:
            for name, buf in model.named_buffers():
                if name in offloaded_buffers:
                    target_device, cpu_buf = offloaded_buffers[name]
                    if name in buf_handles and buf_handles[name].device.type != "cpu":
                        buf.data = buf_handles[name]
                        buf.data.copy_(cpu_buf, non_blocking=True)
                    else:
                        buf.data = cpu_buf.to(device=target_device, non_blocking=True)
            self._offloaded_model_buffers = {}
        offloaded_storages = getattr(self, "_offloaded_runner_storages", None) or []
        for st, target_device, nbytes, cpu_backup in offloaded_storages:
            if st.nbytes() == 0 and nbytes > 0:
                st.resize_(nbytes)
            raw_gpu = torch.empty(0, dtype=torch.uint8, device=target_device).set_(st)
            raw_gpu.copy_(cpu_backup, non_blocking=True)
            del raw_gpu
        self._offloaded_runner_storages = []
        self._standby_cpu_offloaded = False

    def _get_dual_pinned_storage(self, original: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        signature = tuple((name, tuple(t.shape), t.dtype, t.device.type == "cuda") for name, t in original.items())
        cached = getattr(self, "_dual_pinned_cache", None)
        if cached is not None and cached[0] == signature:
            return cached[1]
        use_pin = any(t.device.type == "cuda" for t in original.values())
        if not use_pin:
            storage = {name: torch.empty_like(t, device="cpu", pin_memory=False) for name, t in original.items()}
            self._dual_pinned_cache = (signature, storage, None)
            return storage
        offset = 0
        slices = []
        for name, tensor in original.items():
            alignment = max(tensor.element_size(), 16)
            offset = (offset + alignment - 1) // alignment * alignment
            nbytes = tensor.numel() * tensor.element_size()
            slices.append((name, tensor.dtype, tuple(tensor.shape), offset, nbytes))
            offset += nbytes
        flat_pinned = torch.empty(max(offset, 1), dtype=torch.uint8, device="cpu", pin_memory=True)
        storage = {
            name: flat_pinned[start : start + nbytes].view(dtype).reshape(shape)
            for name, dtype, shape, start, nbytes in slices
        }
        self._dual_pinned_cache = (signature, storage, flat_pinned)
        return storage

    def prepare_cpu_image(self, task: str, step: int, weights: dict):
        model = self.model_runner.model
        params = dict(model.named_parameters())
        required = set(params)
        for packed, sources in getattr(model, "packed_modules_mapping", {}).items():
            for name in tuple(required):
                if f".{packed}." in name:
                    required.remove(name)
                    required.update(name.replace(f".{packed}.", f".{source}.") for source in sources)
        missing_inputs = required - weights.keys()
        if missing_inputs:
            raise ValueError(f"Incomplete HF weight image: {sorted(missing_inputs)}")
        if any(tensor.device.type != "cpu" for tensor in weights.values()):
            raise ValueError("Standby preparation accepts CPU weights only")
        standby_offloaded = getattr(self, "_standby_cpu_offloaded", False)
        original = {name: param.data for name, param in params.items()}
        reference_handles = getattr(self, "_device_param_handles", None) or original
        self._dual_image = None
        self._dual_layout_descriptor = None
        try:
            # Format-convert and shard weights directly into reusable pinned CPU
            # storage while the standby Engine remains in CPU hibernation.
            storage = DualEngineWorkerExtension._get_dual_pinned_storage(self, reference_handles)
            for name, param in params.items():
                param.data = storage[name]
            loaded = model.load_weights(weights.items())
            missing = set(params) - loaded
            if missing:
                raise ValueError(f"Incomplete full-model image; missing parameters: {sorted(missing)}")
            # Some loaders rebind parameter storage to the input image. Retain
            # our owned pinned buffers, never views into transient shared memory.
            with torch.no_grad():
                for name, param in params.items():
                    if param.data.data_ptr() != storage[name].data_ptr():
                        storage[name].copy_(param.detach())
                    param.data = storage[name]
            vllm_cfg = getattr(self.model_runner, "vllm_config", None)
            parallel_cfg = getattr(vllm_cfg, "parallel_config", None)
            model_cfg = getattr(vllm_cfg, "model_config", None)
            self._dual_layout_descriptor = {
                "task": task,
                "step": step,
                "model_arch": type(model).__name__,
                "dtype": str(getattr(model_cfg, "dtype", next(iter(storage.values())).dtype)),
                "tp_size": int(getattr(parallel_cfg, "tensor_parallel_size", 1) or 1),
                "dp_size": int(getattr(parallel_cfg, "data_parallel_size", 1) or 1),
                "pp_size": int(getattr(parallel_cfg, "pipeline_parallel_size", 1) or 1),
                "parameter_count": len(storage),
                "cpu_bytes": sum(p.nbytes for p in storage.values()),
                "pinned_bytes": sum(p.nbytes for p in storage.values() if p.is_pinned()),
            }
            self._dual_image = (task, step, storage)
        finally:
            if not standby_offloaded:
                for name, param in params.items():
                    param.data = original[name]
        return {
            "parameters": len(params),
            "cpu_bytes": self._dual_layout_descriptor["cpu_bytes"],
            "layout_descriptor": dict(self._dual_layout_descriptor),
        }

    def load_cpu_image(self, task: str, step: int):
        image = getattr(self, "_dual_image", None)
        if image is None or image[:2] != (task, step):
            raise ValueError("Prepared image does not match the requested task/version")
        descriptor = getattr(self, "_dual_layout_descriptor", None)
        if descriptor is not None and (descriptor.get("task"), descriptor.get("step")) != (task, step):
            raise ValueError("Prepared layout descriptor does not match the requested task/version")
        DualEngineWorkerExtension.restore_standby_from_cpu(self)
        params = dict(self.model_runner.model.named_parameters())
        started = time.monotonic()
        with torch.no_grad():
            for name, tensor in image[2].items():
                params[name].copy_(tensor, non_blocking=True)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - started
        self._dual_image = None
        self._dual_layout_descriptor = None
        return {
            "copy_seconds": elapsed,
            "parameters": len(params),
            "bytes": sum(tensor.nbytes for tensor in image[2].values()),
            "pinned_bytes": sum(tensor.nbytes for tensor in image[2].values() if tensor.is_pinned()),
        }

    def dual_image_status(self):
        from vllm.device_allocator import get_mem_allocator_instance

        allocator = get_mem_allocator_instance()
        records = allocator.pointer_to_data.values()
        image = getattr(self, "_dual_image", None)
        tensors = image[2].values() if image is not None else ()
        model = self.model_runner.model
        return {
            "pid": os.getpid(),
            "standby_on_cpu": bool(getattr(self, "_standby_cpu_offloaded", False)),
            "model_params_on_cpu": all(p.device.type == "cpu" for p in model.parameters()),
            "model_buffers_on_cpu": all(b.device.type == "cpu" for b in model.buffers()),
            "offloaded_runner_bytes": sum(nb for _, _, nb, _ in getattr(self, "_offloaded_runner_storages", ())),
            "layout_descriptor": getattr(self, "_dual_layout_descriptor", None),
            "allocated_bytes": torch.cuda.memory_allocated(),
            "virtual_pool_bytes": allocator.get_current_usage(),
            "cpu_backup_bytes": sum(
                record.cpu_backup_tensor.nbytes
                for record in allocator.pointer_to_data.values()
                if record.cpu_backup_tensor is not None
            ),
            "cpu_image": image is not None,
            "cpu_image_bytes": sum(tensor.nbytes for tensor in tensors),
            "cpu_image_pinned_bytes": sum(tensor.nbytes for tensor in tensors if tensor.is_pinned()),
            "allocation_tags": sorted({record.tag for record in records}),
        }


class DualEngineServer(vLLMHttpServer):
    def __init__(self, config, index: int):
        super().__init__(
            config=config.actor_rollout_ref.rollout,
            model_config=config.actor_rollout_ref.model,
            rollout_mode=RolloutMode.STANDALONE,
            workers=[],
            replica_rank=index,
            node_rank=0,
            gpus_per_node=1,
            nnodes=1,
            cuda_visible_devices=",".join(str(int(device)) for device in ray.get_gpu_ids()),
        )
        self._image_sleeping = False
        self._prepared_version = None

    def _get_worker_extension_cls(self):
        return "verl.experimental.elastic.dual_engine_vllm.DualEngineWorkerExtension"

    async def sleep_image(self):
        started = time.monotonic()
        if not getattr(self, "_pinned_storage_warmed", False):
            await self.engine.collective_rpc("ensure_dual_pinned_storage")
            self._pinned_storage_warmed = True
        await self.engine.sleep(level=2, mode="wait")
        slept = time.monotonic()
        offload_metrics = await self.engine.collective_rpc("offload_standby_to_cpu")
        offloaded = time.monotonic()
        await self.engine.reset_encoder_cache()
        self._image_sleeping = True
        return {
            "sleep_seconds": slept - started,
            "cpu_offload_seconds": offloaded - slept,
            "encoder_reset_seconds": time.monotonic() - offloaded,
            "workers": offload_metrics,
        }

    async def prepare_image(self, task, step, weights):
        if not self._image_sleeping:
            raise RuntimeError("CPU image preparation requires a sleeping standby Engine")
        self._prepared_version = None
        # vLLM utility RPC kwargs are untyped msgpack and cannot reconstruct
        # arbitrary Tensor dictionaries. Transfer only CPU shared-memory metadata.
        packed = is_packed_cpu_image(weights)
        if packed:
            size = int(weights["size"])
            metadata = weights["metadata"]
            if size <= 0 or not metadata:
                raise ValueError("A packed full-model CPU image cannot be empty")
            blob = ray.get(weights["buffer_ref"])
        else:
            size, metadata = _cpu_image_metadata(weights)
            blob = None
        memory = SharedMemory(create=True, size=size)
        try:
            # Reserve tmpfs pages before copying: an oversized mmap write would
            # otherwise terminate the actor with SIGBUS instead of raising ENOSPC.
            with open(f"/dev/shm/{memory.name}", "r+b", buffering=0) as allocation:
                os.posix_fallocate(allocation.fileno(), 0, size)
            if blob is not None:
                memory.buf[:size] = memoryview(blob)[:size]
                del blob
            else:
                for name, _, _, offset, _ in metadata:
                    tensor = weights[name]
                    view = torch.frombuffer(memory.buf, dtype=torch.uint8, count=tensor.nbytes, offset=offset)
                    view.copy_(tensor.detach().contiguous().reshape(-1).view(torch.uint8))
                    del view
            results = await self.engine.collective_rpc(
                "prepare_cpu_image_shm",
                kwargs={"task": task, "step": step, "name": memory.name, "metadata": metadata},
            )
        finally:
            memory.close()
            memory.unlink()
        self._prepared_version = (task, step)
        return results

    async def activate_image(self, task, step):
        if not self._image_sleeping or self._prepared_version != (task, step):
            raise RuntimeError("Engine activation requires a matching prepared CPU image")
        started = time.monotonic()
        await self.engine.wake_up(tags=["weights", "kv_cache"])
        woke = time.monotonic()
        workers = await self.engine.collective_rpc("load_cpu_image", kwargs={"task": task, "step": step})
        loaded = time.monotonic()
        await self.engine.reset_prefix_cache(reset_connector=True)
        reset = time.monotonic()
        self._weave_draining = False
        self._weave_migration_requests = set()
        await self.engine.resume_generation()
        self.global_steps = step
        self._prepared_version = None
        self._image_sleeping = False
        return {
            "wake_seconds": woke - started,
            "load_rpc_seconds": loaded - woke,
            "cache_reset_seconds": reset - loaded,
            "resume_seconds": time.monotonic() - reset,
            "workers": workers,
        }

    async def image_status(self):
        return {
            "sleeping": self._image_sleeping,
            "workers": await self.engine.collective_rpc("dual_image_status"),
        }
