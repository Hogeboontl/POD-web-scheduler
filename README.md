# POD-web-scheduler

This repository contains the job scheduling code for the POD-web project. It handles all Slurm job submissions on behalf of the web server, keeping job scheduling isolated from the web server user. It is required alongside the `POD-web` repository for the full system to function.

The pod-web repo can be found here: https://github.com/Hogeboontl/POD-web

---

## Dependencies

- **Slurm** — job scheduling
- **Redis** — used to publish job status updates from compute nodes back to the web server
- **Celery** — used to isolate Slurm job submission from the web server user
- **MySQL** — used for storing user data

### Python Environment

A **conda environment** is required for the POD simulation code, as it depends on some older packages. This can be created using `conda_requirements.txt`
A **Python environment** is required to run the celery tasks. this can be created using `requirements.txt`

The python environment can be made with the following commands:
```
python -m venv venv
pip install -r requirements.txt
```

The conda environment can be made with the following commands:
```
conda create --name <env-name>
conda install --yes --file conda_requirements.txt

```

---

## System Architecture

This scheduler is intended to run under a separate user account from the web server, outside any VM the web server may be running in. This user owns the Celery worker files and has direct Slurm access.

### How Job Status Updates Work

Job status updates (`RUNNING`, `COMPLETED`, `FAILED`) are published directly from within the Slurm batch script as it executes on a compute node via Redis. Polling via `sacct` is intentionally avoided to reduce load on the scheduler — this means **Slurm accounting does not need to be configured**.

---

## Setup

The `slurm_scheduler` folder should be placed in the user directory that handles job submissions, separate from the web server user.

### Slurm

Follow the official Slurm documentation to set up the scheduler:
https://slurm.schedmd.com/documentation.html

No Slurm accounting setup is required.

### Redis

Redis must be reachable from **all compute nodes** in the cluster, not just the head node where the web server runs. This is because job status updates are published directly from compute nodes.

Install Redis on the head node (Ubuntu/Debian):

```bash
sudo apt install redis-server
sudo systemctl enable redis-server
sudo systemctl start redis-server
```

Since the web server is self-hosted, localhost configurations are fine for Redis.

**Making `redis-cli` available on compute nodes:** `redis-cli` is served to compute nodes via a shared mount rather than being installed on each node individually — compute nodes execute the binary directly from the mount and connect back to the Redis server on the head node. For small clusters, installing Redis on all nodes directly is also a suitable option.


### Celery 

when configuring celery, it is critical that gevent is used to prevent blocking. The number of concurrent workers can be high due to the small amount of work done by the script. 
A celery config example is given below:
```
[Unit]
Description=Celery Slurm Worker
After=network.target redis.service

[Service]
User=YOURUSER
WorkingDirectory=/PATH/TO/PACKAGE
ExecStart=PATH/TO/venv/bin/celery -A celery_web worker --loglevel=info --concurrency=100 --pool=gevent
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target

```

---

### Environment Configuration

The following variables must be set in the .env file:

```
WEB_LOCATION

REDIS      # Location of the Redis server for all nodes — must be uniform.
           # NOTE: must be in quotes, as it may contain spaces.

env_path   # Path to the conda environment initialization script
env_name   # Name of the conda environment

CELERY_CONCURRENCY #number of gevent workers that can run, since the job submission is almost entirely waiting, this can be much higher than the web server count.
```

