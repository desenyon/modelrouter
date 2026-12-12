FROM golang:1.26-bookworm@sha256:3b99e9aac875be108f84977411858dff8155b1ee26f154a4c025139f7b3353ff AS build
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY . .
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /modelrouter . \
    && MODELROUTER_EMBEDDER_DIR=/embedder /modelrouter embedder fetch \
    && chmod -R a+rX /embedder \
    && mkdir /state

FROM scratch
COPY --from=build /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/
COPY --from=build /modelrouter /modelrouter
COPY --from=build /embedder /embedder
COPY --from=build --chown=65532:65532 /state /state
ENV MODELROUTER_EMBEDDER_DIR=/embedder \
    MODELROUTER_STATE_PATH=/state/learned.json \
    MODELROUTER_LISTEN=0.0.0.0:8787
USER 65532:65532
EXPOSE 8787
ENTRYPOINT ["/modelrouter"]
CMD ["serve"]
