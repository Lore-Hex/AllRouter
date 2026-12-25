# syntax=docker/dockerfile:1

FROM golang:1.27 AS build
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY . .
ARG VERSION=
RUN CGO_ENABLED=0 go build -trimpath -ldflags "-s -w -X main.version=${VERSION}" -o /out/allrouter ./cmd/allrouter

FROM gcr.io/distroless/static-debian12:nonroot
COPY --from=build /out/allrouter /allrouter
# A container's port is reached from outside it, so a token is required:
#   docker run -e ALLROUTER_TOKEN=... -p 8383:8383 allrouter
ENV ALLROUTER_LISTEN=:8383
USER nonroot:nonroot
EXPOSE 8383
ENTRYPOINT ["/allrouter"]
