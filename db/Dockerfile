# Postgres 16 with pgvector, for the long-term memory's embeddings
# (app/memory_store.py).
#
# Built from source on the same alpine image the database was first created
# with, rather than switching to pgvector's own image: that one is Debian,
# whose glibc sorts text differently from alpine's musl, so an existing
# database moved onto it would have its text indexes in the wrong order.
FROM postgres:16-alpine

ARG PGVECTOR_VERSION=0.8.7

# with_llvm=no: the server was built with JIT support, which would otherwise
# want clang to compile pgvector to bitcode as well. OPTFLAGS="": no
# -march=native, so the image runs on any x86-64 machine.
RUN apk add --no-cache --virtual .build-deps build-base git \
    && git clone --depth 1 --branch "v${PGVECTOR_VERSION}" \
        https://github.com/pgvector/pgvector.git /tmp/pgvector \
    && make -C /tmp/pgvector with_llvm=no OPTFLAGS="" \
    && make -C /tmp/pgvector with_llvm=no OPTFLAGS="" install \
    && rm -rf /tmp/pgvector \
    && apk del .build-deps
