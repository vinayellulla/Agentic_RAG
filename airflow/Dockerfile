FROM apache/airflow:2.10.5-python3.12

# Shared libraries needed by Docling's image processing
USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/airflow/data /opt/airflow/models \
    && chown airflow:0 /opt/airflow/data /opt/airflow/models

COPY --chmod=755 entrypoint.sh /rag-entrypoint.sh
COPY requirements-airflow.txt /requirements-airflow.txt

USER airflow
# CPU-only PyTorch, installed first so that Docling does not pull in the much larger GPU build
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision

# Naming apache-airflow here stops pip from changing its version while installing the rest
RUN pip install --no-cache-dir "apache-airflow==${AIRFLOW_VERSION}" -r /requirements-airflow.txt

ENTRYPOINT ["/usr/bin/dumb-init", "--", "/rag-entrypoint.sh"]
