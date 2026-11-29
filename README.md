## HotK: Secure Top-K Queries over Horizontal Data Federations

Top-k queries are widely used to identify the most relevant records from potentially large datasets. When multiple parties hold different records that share the same schema but are prohibited from sharing them, such as hospitals maintaining patient records using standardized electronic health record schemas, providing secure and efficient top-k query processing over such horizontal data federation becomes challenging. Efficiency, practical scalability, and semantic security are not simultaneously guaranteed by existing systems.
We present HotK, a secure top-k protocol over horizontal data federations with semantic security guarantees against colluding semi-honest adversaries. HotK proposes the pruning-preserving execution strategy to retain the efficiency of plaintext algorithm without compromising semantic security guarantee. Experiments on four real-world datasets demonstrate that HotK has practical scalability, incurs overhead within one to two orders of magnitude over plaintext execution, and achieves up to 3231x speedup over existing baselines.

The submission to ICDE '27 is currently under review, the PDF copy of our paper will be released later.

## Interactive ICDE demo

HotK now includes a browser application for **horizontal federation construction**, **interactive secure top-K queries**, **measured execution/communication costs**, and an **all-but-one adversary lab**. It supports custom CSV import, configurable party counts, monotone SQL scoring expressions with templates and schema autocomplete, and independently hosted owner agents. The party-to-party protocol executes over real gRPC with score-only binary encodings and separately encrypted IDs; owner-hosted relations and keys remain on their instances.

```bash
python3 -m venv .venv
.venv/bin/pip install -r demo/requirements.txt
./demo/run.sh --port 8080
```

Open **http://127.0.0.1:8080**. See [the demo guide](demo/README.md) for the four-scenario walkthrough, upload format, security interpretation, extension points, and validation. This horizontal demo does not require the SEAL bindings used by vertical PIR.

## Parameters and roles

HotK is parameterized by the number of parties **m** and a corruption threshold **w**. The implementation CLI uses `num_parties` and `num_workers`; they map to the paper notation as follows.

| Symbol | CLI argument | Meaning |
|--------|--------------|---------|
| **m** | `num_parties` | Number of parties. Each party holds a disjoint horizontal partition of the dataset (same schema, different rows). |
| **w + 1** | `num_workers` | Number of mixnet workers. HotK deploys **w + 1** workers; the first worker slot is the **moderator** that aggregates after the refresh round. |

**Identity:** `num_workers = w + 1`, equivalently `w = num_workers − 1`.

Example (default `docker-compose.yml`): **m = 3** parties, corruption threshold **w = 1**, **`num_workers = w + 1 = 2`** mixnet workers, plus one optional **coordinator** process for local orchestration (Docker Compose only; not counted in *m* or *w*).

| Role | Count | Holds data? |
|------|-------|-------------|
| Party | **m** | Yes — horizontal row partition |
| Mixnet worker | **w + 1** | No — secure shuffle / top-k logic |
| Coordinator | 1 (optional) | No — startup sync in containerized runs |

## Dependencies

HotK has been tested on **Python 3.11**. The reference environment is **Ubuntu 24.04 LTS (Noble Numbat)**; Ubuntu 22.04 is also supported with the same package list.

Each party, worker, and coordinator in a distributed run needs the dependencies below. For a containerized deployment, install them in the image (see `Dockerfile`).

### Ubuntu 24.04 (Debian-based Linux)

Install Python 3.11 and then install build tools and native libraries used by gRPC, and the optional Cython accelerators:

```bash
sudo apt update && sudo apt upgrade -y

sudo apt install -y \
    software-properties-common \
    build-essential \
    cmake \
    git \
    curl \
    wget \
    libgmp-dev \
    libssl-dev \
    libmpfr-dev \
    libmpc-dev \
    libomp-dev \
    python3-pip \
    openssh-client \
    net-tools \
    iproute2

sudo add-apt-repository ppa:deadsnakes/ppa -y
sudo apt update
sudo apt install -y \
    python3.11 \
    python3.11-dev \
    python3.11-venv \
    python3.11-distutils

curl -sS https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
python3.11 /tmp/get-pip.py
rm /tmp/get-pip.py
```

## Network ports

HotK horizontal federation uses **gRPC point-to-point transport** between parties and workers (`FEDTOPK_TRANSPORT=grpc`, the default for `horizontal`).

| Port | Role | Direction | Purpose |
|------|------|-----------|---------|
| **2000** | Each party and worker | Inbound on that host | gRPC server (`0.0.0.0:2000` by default). All other participants must be able to connect to this port. |
| **3999** | Coordinator / manager host | Inbound on coordinator | Multiprocessing `SyncManager` used by the Docker Compose coordinator container (`fedtopk-moderator`). Override with `MANAGER_PORT`. |

Custom ports are supported by passing `host:port` entries in the address list (see [Distributed setup](#distributed-setup) below). When every node runs on its own machine, assign a **unique reachable IP/hostname** per role and open **TCP 2000** (or your chosen port) on each party and worker firewall/security group.

## Installation

Run these steps from the repository root (`hotk/`), with `codebase/` as the working directory for build commands.

### Clone repository

```bash
git clone --recurse-submodules https://github.com/golden-eggs-lab/hotk.git
cd hotk/codebase
```

### Create virtual environment

```bash
python3.11 -m venv Kenv
source Kenv/bin/activate
pip install -Ur ../requirements.txt
pip install cython   # needed to build optional fastmixnet extensions
```

### Build Microsoft SEAL (only needed for the legacy vertical PIR path)

```bash
git clone https://github.com/microsoft/SEAL.git extern/SEAL
cd extern/SEAL && git checkout v4.0.0
mkdir -p build && cd build
cmake .. -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release
make -j"$(nproc)" && sudo make install
sudo ldconfig
cd ../../..
export LD_LIBRARY_PATH=/usr/local/lib:${LD_LIBRARY_PATH}
```

### Build optional Cython accelerators

```bash
python setup.py build_ext --inplace
python -c 'from fastmixnet import is_fast_available; print("fastmixnet:", is_fast_available())'
```

If compilation fails, HotK falls back to pure Python; performance will be lower but correctness is preserved.

Environment variables used by the default secure horizontal configuration (matching `docker-compose.yml`):

```bash
export PYTHONPATH=$PWD/src
export LD_LIBRARY_PATH=/usr/local/lib:${LD_LIBRARY_PATH}
export FEDTOPK_ENABLE_MMB_FAST=1
export FEDTOPK_ENABLE_EC_MMB_FAST=1
export FEDTOPK_ENABLE_REFRESH_FAST=1
export FEDTOPK_ENABLE_MASK_POOL=1
```

### Quick start with Docker Compose

From `codebase/` after installation (or rely on the image build in `Dockerfile`):

```bash
docker compose build
docker compose up
```

This launches the example query: dataset `raisin`, `l1` normalization, equal query weights, `k=16`, **m = 3**, **w = 1** (`num_workers = 2`), `horizontal secure` mode.

### Manual multi-process launch (same commands as Compose)

Activate the venv and export paths as in [Installation](#installation). Start **one process per terminal/container**, substituting hostnames for your deployment.

Set **m**, **w**, then pass `num_parties = m` and `num_workers = w + 1`:

```bash
m=3
w=1

ADDRS='fedtopk-worker-1,fedtopk-worker-2,fedtopk-party-1,fedtopk-party-2,fedtopk-party-3,fedtopk-moderator'
ARGS="raisin l1 equal 16 ${m} $((w + 1)) horizontal secure"

# Parties (role_number 0 … m−1)
Kenv/bin/python3.11 src/party.py  $ARGS 0 $ADDRS
Kenv/bin/python3.11 src/party.py  $ARGS 1 $ADDRS
Kenv/bin/python3.11 src/party.py  $ARGS 2 $ADDRS

# Workers / moderator (role_number m … m+w; w+1 workers total)
Kenv/bin/python3.11 src/worker.py $ARGS 3 $ADDRS
Kenv/bin/python3.11 src/worker.py $ARGS 4 $ADDRS
```

On real multi-host deployments, replace Docker service names with **reachable IP addresses or DNS names**, ensure clocks are reasonably synchronized, and verify connectivity:

### Using your own dataset

1. Add a preprocessed CSV to `data/processed/` as `l1_<name>.csv` or `l2_<name>.csv` (attribute columns only; one row per record).
2. Copy the file to every party host.
3. Pass `<name>` as the dataset argument in the commands above.

## Running Benchmark with Existing MPC Frameworks

More details are in [baseline/README.md](baseline/README.md) if present in your checkout.

## Acknowledgement and License

HotK can be built on any additive homomorphic encryption, and the baseline experiments conver multiple existing SOTA privacy-preserving query processing systems.

[MIT LICENSE](LICENSE)

## Question / Help / Bug

If you encounter any problems while using HotK and need our help, please [click](https://github.com/golden-eggs-lab/hotk/issues/new/) to report the problem.
