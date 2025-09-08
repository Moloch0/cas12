import subprocess
import re
import os


def get_next_version(directory):
    if not os.path.exists(directory):
        return 0
    versions = [
        int(re.search(r"version_(\d+)", d).group(1))
        for d in os.listdir(directory)
        if re.search(r"version_(\d+)", d)
    ]
    return max(versions) + 1 if versions else 0


def gpu_with_least_memory_used():
    # 获取GPU信息
    result = subprocess.run(["nvidia-smi"], stdout=subprocess.PIPE)
    output = result.stdout.decode("utf-8")

    # 使用正则表达式解析nvidia-smi的输出
    gpu_info_pattern = re.compile(
        r"\|\s+(\d+)\s+NVIDIA.*?\|\s+(\d+)MiB / (\d+)MiB", re.DOTALL
    )
    matches = gpu_info_pattern.findall(output)

    if not matches:
        raise ValueError("无法解析nvidia-smi输出")

    # 查找运行任务数量最少的GPU
    gpu_info = []
    for match in matches:
        gpu_id, memory_used, memory_total = match
        gpu_info.append(
            {
                "gpu_id": gpu_id.strip(),
                "memory_used": memory_used.strip(),
                "memory_total": memory_total.strip(),
            }
        )

    # 根据已用内存排序，选取内存使用最少的GPU
    gpu_with_least_memory_used = min(gpu_info, key=lambda x: int(x["memory_used"]))
    print(
        f"GPU ID: {gpu_with_least_memory_used['gpu_id']}, Memory Used: {gpu_with_least_memory_used['memory_used']} MiB, Memory Total: {gpu_with_least_memory_used['memory_total']} MiB"
    )

    return int(gpu_with_least_memory_used["gpu_id"])
