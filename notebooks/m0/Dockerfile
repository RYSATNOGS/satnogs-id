# satnogs-id Milestone-0 throwaway probe env. The container IS the environment — no host venv.
# (rffit/strf NOT needed for the M0 separability probe; this is the minimal scorer image.)
FROM python:slim

# libgomp1: OpenMP runtime used by numpy/scipy on slim images.
# HDF5 headers and a C toolchain let pip build h5py when a wheel is unavailable.
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev libgomp1 libhdf5-dev pkg-config \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /m0
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

CMD ["python", "-c", "import skyfield, h5py, numpy, scipy; print('m0 probe env ready (py', __import__('sys').version.split()[0], ')')"]
