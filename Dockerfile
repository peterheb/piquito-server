# Build from the directory that holds both trees:
#   docker build -f piquito-server/Dockerfile -t piquito-server .
FROM rust:1-slim-bookworm AS build
RUN apt-get update && apt-get install -y --no-install-recommends make
COPY libpiquito /src/libpiquito
COPY piquito-server /src/piquito-server
WORKDIR /src/piquito-server
RUN make -C ../libpiquito libpiquito.a && CARGO_PROFILE_RELEASE_DEBUG=0 cargo build --release --locked

FROM gcr.io/distroless/cc-debian12:nonroot
COPY --from=build /src/piquito-server/target/release/piquito-server /usr/local/bin/
USER 65532:65532
EXPOSE 8000
ENTRYPOINT ["piquito-server", "-l", "0.0.0.0:8000"]
