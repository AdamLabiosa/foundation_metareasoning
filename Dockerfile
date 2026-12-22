# CHTC job image: Python 3.13 + this project's locked dependencies + JAX. No code baked in: each job unpacks the
# code tarball from /staging (cluster/eval.sh) and runs it with PYTHONPATH.
#
# Build for the cluster's x86 nodes from this Mac (start Docker Desktop first), then push:
#   CPU pool (default, cluster/eval.sub):
#     docker buildx build --platform linux/amd64 -t labiosa/rl_meta_agents:0.2.0-cpu --push .
#   GPU pool (cluster/eval_gpu.sub):
#     docker buildx build --platform linux/amd64 --build-arg JAX_CUDA=cuda12 \
#       -t labiosa/rl_meta_agents:0.2.0-cuda12 --push .
# Bump the tag on every rebuild (execute nodes may serve a stale cached image) and match it in the .sub file.
#
# JAX_CUDA=cpu installs plain JAX (a small image). cuda12 runs on the many CHTC GPU nodes with CUDA 12.x drivers;
# cuda13 needs a CUDA 13 driver (then raise gpus_minimum_runtime in cluster/eval_gpu.sub to 13.0).
FROM python:3.13-slim
ARG JAX_CUDA=cpu

ENTRYPOINT []
CMD ["/bin/bash"]
WORKDIR /opt/meta_agents

# uv, and the training environment in /opt/train: exactly the laptop's locked versions (plus JAX's CUDA plugin at
# the locked JAX version for a GPU image). Readable by every user (Apptainer runs jobs as the submitting user).
RUN pip install --no-cache-dir uv
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --no-dev --no-emit-project --no-hashes -o /tmp/requirements.txt \
 && JAX_VERSION="$(grep -E '^jax==' /tmp/requirements.txt | cut -d= -f3 | cut -d' ' -f1)" \
 && if [ "${JAX_CUDA}" = "cpu" ]; then JAX_SPEC="jax==${JAX_VERSION}"; else JAX_SPEC="jax[${JAX_CUDA}]==${JAX_VERSION}"; fi \
 && uv venv /opt/train --python /usr/local/bin/python3.13 \
 && UV_CACHE_DIR=/opt/uv-cache uv pip install --python /opt/train/bin/python -r /tmp/requirements.txt "${JAX_SPEC}" \
 && rm -rf /opt/uv-cache /tmp/requirements.txt \
 && chmod -R a+rX /opt/train

# Fail the build, not a job (JAX is checked on the CPU here; eval.sh prints the job's devices).
RUN JAX_PLATFORMS=cpu /opt/train/bin/python -c "\
import jax, flax, optax, hydra, pandas, wandb, matplotlib; \
print('python', __import__('sys').version.split()[0], '| jax', jax.__version__, '| flax', flax.__version__, '| ${JAX_CUDA}')"

ENV PATH=/opt/train/bin:${PATH} \
    PYTHONUNBUFFERED=1
