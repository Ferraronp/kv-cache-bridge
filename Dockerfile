ARG COLAB_RUNTIME=europe-docker.pkg.dev/colab-images/public/runtime@sha256:cbc4a92ccb2be240bcd0f4eb5e83ee632cd870c0fa769cb62ea2326ba7ce56d7
FROM ${COLAB_RUNTIME}

ENV KV_BRIDGE_LOCAL=1 \
    KV_BRIDGE_STATE=/var/lib/kv-cache-bridge

COPY colab_t4/ /opt/kv-cache-bridge/colab_t4/
COPY assets/ /opt/kv-cache-bridge/assets/
COPY notebooks/ /opt/kv-cache-bridge/notebooks/
COPY native/ /opt/kv-cache-bridge/native/
