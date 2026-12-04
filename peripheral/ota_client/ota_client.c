/* Copyright (c) 2025-2026, Canaan Bright Sight Co., Ltd
 *
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * K230 OTA v2 Resumable HTTP(S) Client Demo
 *
 * Supports:
 *   - HTTP/1.1 & HTTPS (mbedTLS) with optional CA cert verification
 *   - Resumable downloads via HTTP Range: bytes=<offset>- with retries & backoff
 *   - JSON manifest polling ("check" / "update") using cJSON
 *   - Direct-to-flash streaming mode (--stream) for zero-disk-staging updates
 *   - Signed .kota packages + KFS1 filesystem overlays via libk230_ota
 */
#include "k230_ota.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include "cJSON.h"
#include "mbedtls/ctr_drbg.h"
#include "mbedtls/entropy.h"
#include "mbedtls/error.h"
#include "mbedtls/net_sockets.h"
#include "mbedtls/sha256.h"
#include "mbedtls/ssl.h"
#include "mbedtls/x509_crt.h"

#define OTA_CLIENT_IO_BUF_SIZE      (32 * 1024)
#define OTA_CLIENT_HDR_MAX_SIZE     8192
#define OTA_CLIENT_URL_MAX          2048 /* URLs, paths and Location (presigned CDN URLs are long) */
#define OTA_CLIENT_VALIDATOR_MAX    512  /* ETag / Last-Modified kept for If-Range */
#define OTA_CLIENT_REQ_MAX          (OTA_CLIENT_URL_MAX + OTA_CLIENT_VALIDATOR_MAX + 512)
#define OTA_CLIENT_MAX_REDIRECTS    4
#define OTA_CLIENT_MAX_CONNS        512  /* hard cap on connections per download */
#define OTA_CLIENT_MAX_RETRIES      (OTA_CLIENT_MAX_CONNS - 1)
#define OTA_CLIENT_DEFAULT_RETRIES  5
#define OTA_CLIENT_DEFAULT_TIMEOUT  15
#define OTA_CLIENT_DEFAULT_OUT      "/data/ota_download.kota"

typedef struct {
    int  use_tls;
    char host[256];
    char port[16];
    char path[OTA_CLIENT_URL_MAX];
} parsed_url_t;

typedef struct {
    int                      use_tls;
    int                      sock_fd;
    mbedtls_net_context      net;
    mbedtls_ssl_context      ssl;
    mbedtls_ssl_config       conf;
    mbedtls_x509_crt         cacert;
    mbedtls_ctr_drbg_context drbg;
    mbedtls_entropy_context  entropy;
    int                      tls_inited;
    int                      tls_connected;
    int                      timeout_sec;
} http_conn_t;

typedef struct {
    const char         *ca_cert_path;
    int                 insecure;
    int                 retries;
    int                 timeout_sec;
    int                 stream_direct;
    int                 force_update;
    int                 auto_reboot;
    const char         *out_path;
    k230_ota_opts_t     ota_opts;
    k230_ota_sig_algo_t pubkey_algo;
    const char         *pubkey_path;
} client_cfg_t;

/* ==================== URL & Transport Helpers ==================== */

static int parse_url(const char *url, parsed_url_t *out)
{
    const char *p = url;
    const char *host_start, *host_end, *path_start;
    size_t host_len;

    memset(out, 0, sizeof(*out));
    if (strncmp(p, "https://", 8) == 0) {
        out->use_tls = 1;
        strcpy(out->port, "443");
        p += 8;
    } else if (strncmp(p, "http://", 7) == 0) {
        out->use_tls = 0;
        strcpy(out->port, "80");
        p += 7;
    } else {
        return -1;
    }

    host_start = p;
    path_start = strchr(p, '/');
    if (path_start) {
        host_end = path_start;
        if (strlen(path_start) >= sizeof(out->path)) {
            fprintf(stderr, "[ota_client] URL path too long (%zu B, max %zu)\n",
                    strlen(path_start), sizeof(out->path) - 1);
            return -1;
        }
        strcpy(out->path, path_start);
    } else {
        host_end = p + strlen(p);
        strcpy(out->path, "/");
    }

    const char *colon = memchr(host_start, ':', (size_t)(host_end - host_start));
    if (colon) {
        host_len = (size_t)(colon - host_start);
        size_t port_len = (size_t)(host_end - (colon + 1));
        if (port_len == 0 || port_len >= sizeof(out->port))
            return -1;
        memcpy(out->port, colon + 1, port_len);
        out->port[port_len] = '\0';
    } else {
        host_len = (size_t)(host_end - host_start);
    }

    if (host_len == 0 || host_len >= sizeof(out->host))
        return -1;
    memcpy(out->host, host_start, host_len);
    out->host[host_len] = '\0';
    return 0;
}

static void conn_close(http_conn_t *c)
{
    if (c->tls_inited) {
        if (c->tls_connected)
            mbedtls_ssl_close_notify(&c->ssl);
        mbedtls_net_free(&c->net);
        mbedtls_x509_crt_free(&c->cacert);
        mbedtls_ssl_free(&c->ssl);
        mbedtls_ssl_config_free(&c->conf);
        mbedtls_ctr_drbg_free(&c->drbg);
        mbedtls_entropy_free(&c->entropy);
        c->tls_inited = 0;
        c->tls_connected = 0;
    }
    if (c->sock_fd >= 0) {
        close(c->sock_fd);
        c->sock_fd = -1;
    }
}

static int64_t monotonic_ms(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
        return -1;
    return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static int wait_socket(int fd, short events, int64_t deadline)
{
    struct pollfd pfd = { .fd = fd, .events = events };
    for (;;) {
        int64_t now = monotonic_ms();
        if (now < 0 || now >= deadline) {
            errno = ETIMEDOUT;
            return -1;
        }
        int ret = poll(&pfd, 1, (int)(deadline - now));
        if (ret > 0) {
            if (pfd.revents & POLLNVAL) {
                errno = EBADF;
                return -1;
            }
            if (pfd.revents & POLLERR) {
                int error = 0;
                socklen_t len = sizeof(error);
                if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &error, &len) == 0 && error)
                    errno = error;
                else
                    errno = ECONNRESET;
                return -1;
            }
            if (pfd.revents & events)
                return 0;
            if (pfd.revents & POLLHUP) {
                /* Let a reader drain buffered data or observe clean EOF. */
                if (events & POLLIN)
                    return 0;
                int error = 0;
                socklen_t len = sizeof(error);
                if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &error, &len) == 0 && error)
                    errno = error;
                else
                    errno = ECONNRESET;
                return -1;
            }
        }
        if (ret == 0) {
            errno = ETIMEDOUT;
            return -1;
        }
        if (errno != EINTR)
            return -1;
    }
}

static int set_sock_timeout(int fd, int sec)
{
    struct timeval tv;
    tv.tv_sec = sec;
    tv.tv_usec = 0;
    if (setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) != 0 ||
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)) != 0)
        return -1;
    return 0;
}

static int tcp_connect(const parsed_url_t *u, int timeout_sec)
{
    struct addrinfo hints, *res = NULL, *rp;
    int fd = -1, saved = ETIMEDOUT;
    int64_t deadline;

    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(u->host, u->port, &hints, &res) != 0 || !res) {
        fprintf(stderr, "[ota_client] DNS resolve failed for %s:%s\n", u->host, u->port);
        return -1;
    }
    deadline = monotonic_ms();
    if (deadline < 0) {
        freeaddrinfo(res);
        return -1;
    }
    deadline += (int64_t)timeout_sec * 1000;
    for (rp = res; rp; rp = rp->ai_next) {
        int flags, error = 0;
        socklen_t error_len = sizeof(error);

        if (monotonic_ms() >= deadline)
            break;
        fd = socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (fd < 0)
            continue;
        flags = fcntl(fd, F_GETFL, 0);
        if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) {
            saved = errno;
        } else if (connect(fd, rp->ai_addr, rp->ai_addrlen) == 0 ||
                   (errno == EINPROGRESS && wait_socket(fd, POLLOUT, deadline) == 0 &&
                    getsockopt(fd, SOL_SOCKET, SO_ERROR, &error, &error_len) == 0 && error == 0)) {
            if (fcntl(fd, F_SETFL, flags) == 0 && set_sock_timeout(fd, timeout_sec) == 0)
                break;
            saved = errno;
        } else {
            saved = error ? error : errno;
        }
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    if (fd < 0) {
        errno = saved;
        fprintf(stderr, "[ota_client] TCP connect failed to %s:%s (errno=%d)\n",
                u->host, u->port, errno);
    }
    return fd;
}

static int conn_open(http_conn_t *c, const parsed_url_t *u, const client_cfg_t *cfg)
{
    memset(c, 0, sizeof(*c));
    c->sock_fd = -1;
    c->use_tls = u->use_tls;
    c->timeout_sec = cfg->timeout_sec;

    if (!u->use_tls) {
        c->sock_fd = tcp_connect(u, cfg->timeout_sec);
        return c->sock_fd < 0 ? -1 : 0;
    }

    /* HTTPS via mbedTLS */
    static const char *pers = "k230_ota_client";
    static int warned_insecure;
    int ret;

    if (!cfg->ca_cert_path && !cfg->insecure) {
        fprintf(stderr, "[ota_client] refusing HTTPS to %s: no --ca-cert <pem> given "
                "(--insecure skips certificate verification, development only)\n", u->host);
        return -1;
    }

    mbedtls_net_init(&c->net);
    mbedtls_ssl_init(&c->ssl);
    mbedtls_ssl_config_init(&c->conf);
    mbedtls_x509_crt_init(&c->cacert);
    mbedtls_ctr_drbg_init(&c->drbg);
    mbedtls_entropy_init(&c->entropy);
    c->tls_inited = 1;

    ret = mbedtls_ctr_drbg_seed(&c->drbg, mbedtls_entropy_func, &c->entropy,
                                (const unsigned char *)pers, strlen(pers));
    if (ret != 0)
        goto tls_fail;

    if (cfg->ca_cert_path) {
        ret = mbedtls_x509_crt_parse_file(&c->cacert, cfg->ca_cert_path);
        if (ret < 0) {
            fprintf(stderr, "[ota_client] load CA cert %s failed (-0x%04x)\n",
                    cfg->ca_cert_path, -ret);
            goto tls_fail;
        }
    }

    c->net.fd = tcp_connect(u, cfg->timeout_sec);
    if (c->net.fd < 0)
        goto tls_fail;

    ret = mbedtls_ssl_config_defaults(&c->conf, MBEDTLS_SSL_IS_CLIENT,
                                      MBEDTLS_SSL_TRANSPORT_STREAM,
                                      MBEDTLS_SSL_PRESET_DEFAULT);
    if (ret != 0)
        goto tls_fail;

    if (!cfg->insecure) {
        mbedtls_ssl_conf_ca_chain(&c->conf, &c->cacert, NULL);
        mbedtls_ssl_conf_authmode(&c->conf, MBEDTLS_SSL_VERIFY_REQUIRED);
    } else {
        if (!warned_insecure) {
            warned_insecure = 1;
            fprintf(stderr, "[ota_client] WARNING: --insecure: TLS server certificate is NOT verified\n");
        }
        mbedtls_ssl_conf_authmode(&c->conf, MBEDTLS_SSL_VERIFY_NONE);
    }
    mbedtls_ssl_conf_rng(&c->conf, mbedtls_ctr_drbg_random, &c->drbg);

    ret = mbedtls_ssl_setup(&c->ssl, &c->conf);
    if (ret != 0)
        goto tls_fail;
    ret = mbedtls_ssl_set_hostname(&c->ssl, u->host);
    if (ret != 0)
        goto tls_fail;

    mbedtls_ssl_set_bio(&c->ssl, &c->net, mbedtls_net_send, mbedtls_net_recv, NULL);

    int64_t now = monotonic_ms();
    if (now < 0)
        goto tls_fail;
    int64_t deadline = now + (int64_t)cfg->timeout_sec * 1000;
    while ((ret = mbedtls_ssl_handshake(&c->ssl)) != 0) {
        if (ret != MBEDTLS_ERR_SSL_WANT_READ && ret != MBEDTLS_ERR_SSL_WANT_WRITE) {
            fprintf(stderr, "[ota_client] TLS handshake failed (-0x%04x)\n", -ret);
            goto tls_fail;
        }
        if (wait_socket(c->net.fd, ret == MBEDTLS_ERR_SSL_WANT_READ ? POLLIN : POLLOUT,
                        deadline) != 0) {
            fprintf(stderr, "[ota_client] TLS handshake timed out\n");
            goto tls_fail;
        }
    }
    c->tls_connected = 1;
    return 0;

tls_fail:
    conn_close(c);
    return -1;
}

static int conn_write_all(http_conn_t *c, const void *buf, size_t len)
{
    const uint8_t *p = (const uint8_t *)buf;
    size_t left = len;
    int64_t now = monotonic_ms();
    if (now < 0)
        return -1;
    int64_t deadline = now + (int64_t)c->timeout_sec * 1000;

    while (left > 0) {
        int n;
        if (c->use_tls) {
            n = mbedtls_ssl_write(&c->ssl, p, left);
            if (n == MBEDTLS_ERR_SSL_WANT_READ || n == MBEDTLS_ERR_SSL_WANT_WRITE) {
                if (wait_socket(c->net.fd, n == MBEDTLS_ERR_SSL_WANT_READ ? POLLIN : POLLOUT,
                                deadline) != 0)
                    return -1;
                continue;
            }
        } else {
            n = (int)send(c->sock_fd, p, left, 0);
            if (n < 0 && errno == EINTR)
                continue;
        }
        if (n <= 0)
            return -1;
        p += (size_t)n;
        left -= (size_t)n;
        now = monotonic_ms();
        if (now < 0)
            return -1;
        deadline = now + (int64_t)c->timeout_sec * 1000;
    }
    return 0;
}

static int conn_read(http_conn_t *c, void *buf, size_t len)
{
    int64_t now = monotonic_ms();
    if (now < 0)
        return -1;
    int64_t deadline = now + (int64_t)c->timeout_sec * 1000;
    for (;;) {
        int n;
        if (c->use_tls) {
            n = mbedtls_ssl_read(&c->ssl, (unsigned char *)buf, len);
            if (n == MBEDTLS_ERR_SSL_WANT_READ || n == MBEDTLS_ERR_SSL_WANT_WRITE) {
                if (wait_socket(c->net.fd, n == MBEDTLS_ERR_SSL_WANT_READ ? POLLIN : POLLOUT,
                                deadline) != 0)
                    return -1;
                continue;
            }
            if (n == MBEDTLS_ERR_SSL_PEER_CLOSE_NOTIFY)
                return 0;
        } else {
            n = (int)recv(c->sock_fd, buf, len, 0);
            if (n < 0 && errno == EINTR)
                continue;
        }
        return n;
    }
}

/* ==================== HTTP/1.1 Request & Response ==================== */

typedef struct {
    int      status;
    int64_t  content_length;       /* -1 if unknown */
    int64_t  content_range_start;  /* -1 if absent */
    int64_t  content_range_total;  /* -1 if absent */
    int      chunked;
    int      etag_mismatch;        /* resumed representation has changed */
    int      range_unusable;       /* 1 if a resumed 206 had no parseable Content-Range */
    int      total_mismatch;       /* 1 if the reported total size differs from the expected one */
    int      location_too_long;    /* 1 if a Location header did not fit location[] (left empty) */
    char     location[OTA_CLIENT_URL_MAX];
    char     etag[OTA_CLIENT_VALIDATOR_MAX];
    char     last_modified[64];
} http_resp_hdr_t;

typedef int (*http_body_cb_t)(const uint8_t *data, size_t len, void *ctx);

static int mem_contains_ci(const char *hay, size_t hay_len, const char *needle)
{
    size_t nlen = strlen(needle);
    if (nlen == 0 || hay_len < nlen)
        return 0;
    for (size_t i = 0; i + nlen <= hay_len; i++) {
        size_t j = 0;
        while (j < nlen && tolower((unsigned char)hay[i + j]) == tolower((unsigned char)needle[j]))
            j++;
        if (j == nlen)
            return 1;
    }
    return 0;
}

static int resolve_redirect_url(const char *base_url, const char *location,
                                char *out, size_t out_sz)
{
    parsed_url_t u;
    int n;

    if (!location || !location[0])
        return -1;
    if (strncmp(location, "http://", 7) == 0 || strncmp(location, "https://", 8) == 0) {
        n = snprintf(out, out_sz, "%s", location);
    } else if (location[0] == '/' && location[1] == '/') {
        /* Network-path reference (RFC 3986 4.2): keep only the scheme of the base */
        n = snprintf(out, out_sz, "%s:%s", strncmp(base_url, "https://", 8) == 0 ? "https" : "http",
                     location);
    } else if (location[0] == '/') {
        if (parse_url(base_url, &u) != 0)
            return -1;
        int def_port = (u.use_tls && strcmp(u.port, "443") == 0) ||
                       (!u.use_tls && strcmp(u.port, "80") == 0);
        n = def_port
            ? snprintf(out, out_sz, "%s://%s%s", u.use_tls ? "https" : "http", u.host, location)
            : snprintf(out, out_sz, "%s://%s:%s%s", u.use_tls ? "https" : "http", u.host, u.port, location);
    } else {
        fprintf(stderr, "[ota_client] unsupported redirect target '%s' (need an absolute URL or path)\n",
                location);
        return -1;
    }
    if (n <= 0 || (size_t)n >= out_sz) {
        fprintf(stderr, "[ota_client] redirect URL too long (max %zu B)\n", out_sz - 1);
        return -1;
    }
    return 0;
}

/*
 * Follow a 301/302/307/308 response. Returns 1 when *cur_url now holds the next
 * URL, 0 if `resp` is not a redirect, -1 on a fatal error (too many hops, a
 * target that cannot be resolved, or HTTPS -> HTTP without --insecure).
 */
static int follow_redirect(char *cur_url, size_t cur_sz, const http_resp_hdr_t *resp,
                           int *redirects, const client_cfg_t *cfg)
{
    char next_url[OTA_CLIENT_URL_MAX];

    if (resp->status != 301 && resp->status != 302 && resp->status != 307 && resp->status != 308)
        return 0;
    if (resp->location_too_long) {
        fprintf(stderr, "[ota_client] redirect Location header too long (max %zu B)\n",
                sizeof(resp->location) - 1);
        return -1;
    }
    if (!resp->location[0])
        return 0;
    if (++*redirects > OTA_CLIENT_MAX_REDIRECTS) {
        fprintf(stderr, "[ota_client] too many redirects (max %d)\n", OTA_CLIENT_MAX_REDIRECTS);
        return -1;
    }
    if (resolve_redirect_url(cur_url, resp->location, next_url, sizeof(next_url)) != 0 ||
        strlen(next_url) >= cur_sz)
        return -1;
    if (strncmp(cur_url, "https://", 8) == 0 && strncmp(next_url, "https://", 8) != 0) {
        if (!cfg->insecure) {
            fprintf(stderr, "[ota_client] refusing redirect from HTTPS to plain HTTP (%s): the transfer "
                    "would lose TLS protection (--insecure allows it, development only)\n", next_url);
            return -1;
        }
        fprintf(stderr, "[ota_client] WARNING: --insecure: following redirect from HTTPS to plain HTTP\n");
    }
    strcpy(cur_url, next_url);
    printf("[ota_client] redirecting -> %s\n", cur_url);
    return 1;
}

/* Strict decimal (digits only, no sign) between optional spaces/tabs; -1 on junk or overflow */
static int parse_dec_u63(const char *p, const char *end, int64_t *out)
{
    uint64_t v = 0;
    int digits = 0;

    while (p < end && (*p == ' ' || *p == '\t'))
        p++;
    while (end > p && (end[-1] == ' ' || end[-1] == '\t'))
        end--;
    for (; p < end; p++) {
        if (*p < '0' || *p > '9')
            return -1;
        if (v > ((uint64_t)INT64_MAX - (uint64_t)(*p - '0')) / 10u)
            return -1;
        v = v * 10u + (uint64_t)(*p - '0');
        digits++;
    }
    if (digits == 0)
        return -1;
    *out = (int64_t)v;
    return 0;
}

/* Copy a header value (OWS trimmed); -1 if it does not fit */
static int copy_hdr_value(const char *v, const char *eol, char *dst, size_t dst_sz)
{
    while (v < eol && (*v == ' ' || *v == '\t'))
        v++;
    while (eol > v && (eol[-1] == ' ' || eol[-1] == '\t'))
        eol--;
    size_t vlen = (size_t)(eol - v);
    dst[0] = '\0';
    if (vlen >= dst_sz)
        return -1;
    memcpy(dst, v, vlen);
    dst[vlen] = '\0';
    return 0;
}

static int parse_http_headers(const char *hdr_str, http_resp_hdr_t *resp)
{
    const char *line = hdr_str;
    memset(resp, 0, sizeof(*resp));
    resp->content_length = -1;
    resp->content_range_start = -1;
    resp->content_range_total = -1;

    if (strncmp(line, "HTTP/", 5) != 0)
        return -1;
    const char *sp = strchr(line, ' ');
    if (!sp)
        return -1;
    resp->status = atoi(sp + 1);

    line = strstr(line, "\r\n");
    while (line) {
        line += 2;
        if (line[0] == '\r' && line[1] == '\n')
            break;
        const char *eol = strstr(line, "\r\n");
        if (!eol)
            break;

        size_t llen = (size_t)(eol - line);
        if (llen >= 15 && strncasecmp(line, "Content-Length:", 15) == 0) {
            int64_t cl;
            if (parse_dec_u63(line + 15, eol, &cl) != 0 ||
                (resp->content_length >= 0 && resp->content_length != cl)) {
                fprintf(stderr, "[ota_client] invalid Content-Length header: %.*s\n", (int)llen, line);
                return -1;
            }
            resp->content_length = cl;
        } else if (llen > 14 && strncasecmp(line, "Content-Range:", 14) == 0) {
            const char *v = line + 14;
            while (v < eol && (*v == ' ' || *v == '\t'))
                v++;
            if (resp->status == 416) {
                int64_t total;
                if (eol - v > 8 && strncasecmp(v, "bytes */", 8) == 0 &&
                    parse_dec_u63(v + 8, eol, &total) == 0)
                    resp->content_range_total = total;
            } else if (eol - v > 6 && strncasecmp(v, "bytes ", 6) == 0) {
                const char *p = v + 6;
                while (p < eol && (*p == ' ' || *p == '\t'))
                    p++;
                const char *dash = memchr(p, '-', (size_t)(eol - p));
                int64_t start;
                if (dash && parse_dec_u63(p, dash, &start) == 0)
                    resp->content_range_start = start;
                const char *slash = memchr(p, '/', (size_t)(eol - p));
                int64_t total;
                if (slash && parse_dec_u63(slash + 1, eol, &total) == 0)
                    resp->content_range_total = total;
            }
        } else if (llen > 18 && strncasecmp(line, "Transfer-Encoding:", 18) == 0) {
            if (mem_contains_ci(line + 18, llen - 18, "chunked"))
                resp->chunked = 1;
        } else if (llen > 9 && strncasecmp(line, "Location:", 9) == 0) {
            if (copy_hdr_value(line + 9, eol, resp->location, sizeof(resp->location)) != 0)
                resp->location_too_long = 1;
        } else if (llen > 14 && strncasecmp(line, "Last-Modified:", 14) == 0) {
            if (copy_hdr_value(line + 14, eol, resp->last_modified, sizeof(resp->last_modified)) != 0)
                fprintf(stderr, "[ota_client] warning: Last-Modified header too long, ignored\n");
        } else if (llen > 5 && strncasecmp(line, "ETag:", 5) == 0) {
            if (copy_hdr_value(line + 5, eol, resp->etag, sizeof(resp->etag)) != 0)
                fprintf(stderr, "[ota_client] warning: ETag longer than %zu B ignored "
                        "(downloads from this server cannot detect a changed file on resume)\n",
                        sizeof(resp->etag) - 1);
        }
        line = eol;
    }
    return 0;
}

static uint8_t *find_crlf(uint8_t *buf, size_t len)
{
    if (len < 2)
        return NULL;
    for (size_t i = 0; i + 1 < len; i++) {
        if (buf[i] == '\r' && buf[i + 1] == '\n')
            return buf + i;
    }
    return NULL;
}

/* A resume validator is an ETag ("..." or W/"...") or a Last-Modified date */
static int validator_is_etag(const char *v)
{
    return v[0] == '"' || strncmp(v, "W/", 2) == 0;
}

/* A weak ETag does not guarantee that saved bytes match a resumed range. */
static int etag_strong_eq(const char *a, const char *b)
{
    return strncmp(a, "W/", 2) != 0 && strncmp(b, "W/", 2) != 0 && strcmp(a, b) == 0;
}

/* Validator to remember from a 200/206 response, or NULL */
static const char *resp_validator(const http_resp_hdr_t *resp)
{
    if (resp->etag[0])
        return resp->etag;
    if (resp->last_modified[0])
        return resp->last_modified;
    return NULL;
}

/*
 * One GET. For range_start > 0, `validator` (from the response the earlier
 * bytes came from) is sent as If-Range when strong (a weak ETag must not be
 * sent there) and checked against the 206. `expect_total` (0 = unknown) is
 * compared with the size the server reports. Every check runs before any
 * body byte reaches on_body().
 */
static int http_get_once(const char *url,
                         uint64_t range_start,
                         const char *validator,
                         uint64_t expect_total,
                         const client_cfg_t *cfg,
                         http_resp_hdr_t *resp_out,
                         http_body_cb_t on_body,
                         void *cb_ctx)
{
    parsed_url_t u;
    http_conn_t conn;
    char *req_buf = NULL;
    char *hdr_buf = NULL;
    uint8_t *io_buf = NULL;
    size_t hdr_len = 0;
    uint64_t received = 0;
    const char *hdr_end = NULL;
    int rc = -1;

    memset(resp_out, 0, sizeof(*resp_out));
    resp_out->content_length = -1;
    resp_out->content_range_start = -1;
    resp_out->content_range_total = -1;

    if (parse_url(url, &u) != 0) {
        fprintf(stderr, "[ota_client] invalid URL: %s\n", url);
        return -1;
    }
    if (conn_open(&conn, &u, cfg) != 0)
        return -1;

    req_buf = (char *)calloc(1, OTA_CLIENT_REQ_MAX);
    hdr_buf = (char *)calloc(1, OTA_CLIENT_HDR_MAX_SIZE + 1);
    io_buf = (uint8_t *)calloc(1, OTA_CLIENT_IO_BUF_SIZE);
    if (!req_buf || !hdr_buf || !io_buf)
        goto out;

    char host_hdr[280];
    int def_port = (u.use_tls && strcmp(u.port, "443") == 0) ||
                   (!u.use_tls && strcmp(u.port, "80") == 0);
    if (def_port)
        snprintf(host_hdr, sizeof(host_hdr), "%s", u.host);
    else
        snprintf(host_hdr, sizeof(host_hdr), "%s:%s", u.host, u.port);

    int req_len;
    const char *if_range = NULL;
    if (validator && validator[0] && strncmp(validator, "W/", 2) != 0)
        if_range = validator;
    if (range_start > 0 && if_range) {
        req_len = snprintf(req_buf, OTA_CLIENT_REQ_MAX,
                           "GET %s HTTP/1.1\r\n"
                           "Host: %s\r\n"
                           "User-Agent: K230-OTA-v2/1.0\r\n"
                           "Range: bytes=%llu-\r\n"
                           "If-Range: %s\r\n"
                           "Connection: close\r\n\r\n",
                           u.path, host_hdr, (unsigned long long)range_start, if_range);
    } else if (range_start > 0) {
        req_len = snprintf(req_buf, OTA_CLIENT_REQ_MAX,
                           "GET %s HTTP/1.1\r\n"
                           "Host: %s\r\n"
                           "User-Agent: K230-OTA-v2/1.0\r\n"
                           "Range: bytes=%llu-\r\n"
                           "Connection: close\r\n\r\n",
                           u.path, host_hdr, (unsigned long long)range_start);
    } else {
        req_len = snprintf(req_buf, OTA_CLIENT_REQ_MAX,
                           "GET %s HTTP/1.1\r\n"
                           "Host: %s\r\n"
                           "User-Agent: K230-OTA-v2/1.0\r\n"
                           "Connection: close\r\n\r\n",
                           u.path, host_hdr);
    }
    if (req_len <= 0 || req_len >= OTA_CLIENT_REQ_MAX) {
        fprintf(stderr, "[ota_client] HTTP request too long\n");
        goto out;
    }

    if (conn_write_all(&conn, req_buf, (size_t)req_len) != 0) {
        fprintf(stderr, "[ota_client] HTTP request write failed\n");
        goto out;
    }

    /* Read until end of HTTP response headers */
    while (hdr_len < OTA_CLIENT_HDR_MAX_SIZE) {
        int n = conn_read(&conn, hdr_buf + hdr_len, OTA_CLIENT_HDR_MAX_SIZE - hdr_len);
        if (n <= 0) {
            fprintf(stderr, "[ota_client] connection closed while reading headers\n");
            goto out;
        }
        hdr_len += (size_t)n;
        hdr_buf[hdr_len] = '\0';
        hdr_end = strstr(hdr_buf, "\r\n\r\n");
        if (hdr_end)
            break;
    }
    if (!hdr_end) {
        fprintf(stderr, "[ota_client] HTTP header too large or malformed\n");
        goto out;
    }

    if (parse_http_headers(hdr_buf, resp_out) != 0) {
        fprintf(stderr, "[ota_client] failed to parse HTTP response header\n");
        goto out;
    }

    /* A resumed request answered with a different validator means the file
     * changed: a 200 is what If-Range produces then, a 206 one without it */
    if (range_start > 0 && (resp_out->status == 200 || resp_out->status == 206 || resp_out->status == 416) &&
        validator && validator[0]) {
        int changed = validator_is_etag(validator)
            ? (strncmp(validator, "W/", 2) == 0 ||
               (resp_out->etag[0] && !etag_strong_eq(validator, resp_out->etag)))
            : (resp_out->last_modified[0] && strcmp(validator, resp_out->last_modified) != 0);
        if (changed) {
            resp_out->etag_mismatch = 1;
            rc = 0;
            goto out;
        }
    }
    /* Redirects, errors, and 200-when-Range-requested are handled by caller without consuming body */
    if ((resp_out->status != 200 && resp_out->status != 206) ||
        (range_start > 0 && resp_out->status == 200)) {
        rc = 0;
        goto out;
    }
    if (range_start == 0 && resp_out->status == 206) {
        fprintf(stderr, "[ota_client] unsolicited partial response to a full GET\n");
        resp_out->range_unusable = 1;
        rc = 0;
        goto out;
    }
    if (range_start > 0 && resp_out->status == 206) {
        if (resp_out->content_range_start < 0) {
            fprintf(stderr, "[ota_client] 206 response without a usable Content-Range\n");
            resp_out->range_unusable = 1;
            rc = 0;
            goto out;
        }
        if ((uint64_t)resp_out->content_range_start != range_start) {
            fprintf(stderr, "[ota_client] Content-Range start mismatch (got %lld, expected %llu)\n",
                    (long long)resp_out->content_range_start, (unsigned long long)range_start);
            resp_out->range_unusable = 1; /* nothing consumed: the caller restarts from 0 */
            rc = 0;
            goto out;
        }
    }
    int64_t total = (resp_out->status == 206) ? resp_out->content_range_total
                  : (resp_out->chunked ? -1 : resp_out->content_length);
    if (total >= 0) {
        if (expect_total && (uint64_t)total != expect_total) {
            fprintf(stderr, "[ota_client] server reports %lld B, expected %llu B\n",
                    (long long)total, (unsigned long long)expect_total);
            resp_out->total_mismatch = 1;
            rc = 0;
            goto out;
        }
        expect_total = (uint64_t)total;
    }
    if (expect_total && range_start > expect_total)
        goto size_mismatch;
    uint64_t remaining = expect_total ? expect_total - range_start : UINT64_MAX;

    const uint8_t *body_init = (const uint8_t *)(hdr_end + 4);
    size_t body_init_len = hdr_len - (size_t)(body_init - (const uint8_t *)hdr_buf);

    if (!resp_out->chunked) {
        if (resp_out->content_length >= 0 &&
            (uint64_t)resp_out->content_length < body_init_len)
            body_init_len = (size_t)resp_out->content_length;
        if (body_init_len > remaining)
            goto size_mismatch;
        if (body_init_len > 0) {
            if (on_body(body_init, body_init_len, cb_ctx) != 0)
                goto out;
            received += body_init_len;
        }
        while (resp_out->content_length < 0 || received < (uint64_t)resp_out->content_length) {
            size_t want = OTA_CLIENT_IO_BUF_SIZE;
            if (resp_out->content_length >= 0) {
                uint64_t rem = (uint64_t)resp_out->content_length - received;
                if (rem < want)
                    want = (size_t)rem;
            }
            int n = conn_read(&conn, io_buf, want);
            if (n < 0)
                goto out;
            if (n == 0)
                break;
            if ((uint64_t)n > remaining - received)
                goto size_mismatch;
            if (on_body(io_buf, (size_t)n, cb_ctx) != 0)
                goto out;
            received += (size_t)n;
        }
        if (resp_out->content_length >= 0 && received < (uint64_t)resp_out->content_length) {
            fprintf(stderr, "[ota_client] truncated HTTP body (%llu/%lld B)\n",
                    (unsigned long long)received, (long long)resp_out->content_length);
            goto out;
        }
        rc = 0;
    } else {
        /* Chunked transfer decoding */
        size_t buf_len = 0;
        uint8_t *cbuf = (uint8_t *)calloc(1, OTA_CLIENT_IO_BUF_SIZE * 2);
        if (!cbuf)
            goto out;
        if (body_init_len > 0) {
            memcpy(cbuf, body_init, body_init_len);
            buf_len = body_init_len;
        }

        for (;;) {
            /* Find chunk size line */
            char *crlf = NULL;
            while ((crlf = (char *)find_crlf(cbuf, buf_len)) == NULL) {
                if (buf_len >= OTA_CLIENT_IO_BUF_SIZE * 2) {
                    fprintf(stderr, "[ota_client] malformed HTTP chunk size line\n");
                    free(cbuf);
                    goto out;
                }
                int n = conn_read(&conn, cbuf + buf_len, OTA_CLIENT_IO_BUF_SIZE * 2 - buf_len);
                if (n <= 0) {
                    free(cbuf);
                    goto out;
                }
                buf_len += (size_t)n;
            }
            /* chunk-size = 1*HEXDIG (no sign, no 0x), then optional BWS and ";ext" */
            const char *cp = (const char *)cbuf;
            uint64_t parsed_sz = 0;
            int hex_digits = 0, bad_size = 0;
            for (; cp < crlf && isxdigit((unsigned char)*cp); cp++, hex_digits++) {
                unsigned d = isdigit((unsigned char)*cp) ? (unsigned)(*cp - '0')
                                                         : (unsigned)(tolower((unsigned char)*cp) - 'a' + 10);
                if (parsed_sz > (UINT64_MAX >> 4)) {
                    bad_size = 1; /* overflow */
                    break;
                }
                parsed_sz = (parsed_sz << 4) | d;
            }
#if SIZE_MAX < UINT64_MAX
            if (parsed_sz > SIZE_MAX)
                bad_size = 1;
#endif
            while (!bad_size && cp < crlf && (*cp == ' ' || *cp == '\t'))
                cp++;
            if (bad_size || hex_digits == 0 || (cp < crlf && *cp != ';')) {
                fprintf(stderr, "[ota_client] malformed HTTP chunk size\n");
                free(cbuf);
                goto out;
            }
            size_t chunk_sz = (size_t)parsed_sz;
            size_t consumed = (size_t)((uint8_t *)crlf - cbuf) + 2;
            memmove(cbuf, cbuf + consumed, buf_len - consumed);
            buf_len -= consumed;

            if (chunk_sz == 0) {
                rc = 0;
                break;
            }
            if (chunk_sz > remaining - received) {
                free(cbuf);
                goto size_mismatch;
            }

            size_t chunk_left = chunk_sz;
            while (chunk_left > 0) {
                if (buf_len == 0) {
                    int n = conn_read(&conn, cbuf, OTA_CLIENT_IO_BUF_SIZE);
                    if (n <= 0) {
                        free(cbuf);
                        goto out;
                    }
                    buf_len = (size_t)n;
                }
                size_t take = (buf_len < chunk_left) ? buf_len : chunk_left;
                if (on_body(cbuf, take, cb_ctx) != 0) {
                    free(cbuf);
                    goto out;
                }
                memmove(cbuf, cbuf + take, buf_len - take);
                buf_len -= take;
                chunk_left -= take;
                received += take;
            }

            /* Consume trailing CRLF after chunk payload */
            while (buf_len < 2) {
                int n = conn_read(&conn, cbuf + buf_len, OTA_CLIENT_IO_BUF_SIZE - buf_len);
                if (n <= 0) {
                    free(cbuf);
                    goto out;
                }
                buf_len += (size_t)n;
            }
            if (cbuf[0] != '\r' || cbuf[1] != '\n') {
                fprintf(stderr, "[ota_client] malformed HTTP chunk terminator\n");
                free(cbuf);
                goto out;
            }
            memmove(cbuf, cbuf + 2, buf_len - 2);
            buf_len -= 2;
        }
        free(cbuf);
    }
    /* A clean 200 describes the entire representation, not a capped range. */
    if (resp_out->status == 200 && expect_total && received != expect_total)
        goto size_mismatch;
    goto out;

size_mismatch:
    fprintf(stderr, "[ota_client] response body does not match expected package size\n");
    resp_out->total_mismatch = 1;
    rc = 0;
out:
    free(req_buf);
    free(hdr_buf);
    free(io_buf);
    conn_close(&conn);
    return rc;
}

/* ==================== Resumable File Download ==================== */

static uint64_t resp_total_bytes(const http_resp_hdr_t *resp)
{
    if (!resp)
        return 0;
    if (resp->content_range_total > 0)
        return (uint64_t)resp->content_range_total;
    if (resp->status == 200 && !resp->chunked && resp->content_length > 0)
        return (uint64_t)resp->content_length;
    return 0;
}

static void report_progress(const char *label, uint64_t written, uint64_t total,
                            int step_pct, int *last_pct, uint64_t *last_bytes)
{
    if (total > 0) {
        int pct = (written >= total) ? 100 : (int)((written * 100ULL) / total);
        if (pct >= *last_pct + step_pct || (pct == 100 && *last_pct < 100)) {
            *last_pct = pct;
            printf("[ota_client] %s %d%% (%llu/%llu B)\n",
                   label, pct, (unsigned long long)written, (unsigned long long)total);
            fflush(stdout);
        }
    } else if (written >= *last_bytes + (512ULL * 1024ULL)) {
        *last_bytes = written;
        printf("[ota_client] %s %llu B\n", label, (unsigned long long)written);
        fflush(stdout);
    }
}

typedef struct {
    int                    fd;
    uint64_t               written;
    uint64_t               total_expected;
    const http_resp_hdr_t *resp;
    int                    last_pct;
    uint64_t               last_bytes;
} file_dl_ctx_t;

static int on_file_chunk(const uint8_t *data, size_t len, void *vctx)
{
    file_dl_ctx_t *ctx = (file_dl_ctx_t *)vctx;
    size_t left = len;
    const uint8_t *p = data;

    while (left > 0) {
        ssize_t n = write(ctx->fd, p, left);
        if (n <= 0) {
            if (n < 0 && errno == EINTR)
                continue;
            fprintf(stderr, "[ota_client] write staging file failed (errno=%d)\n", errno);
            return -1;
        }
        p += (size_t)n;
        left -= (size_t)n;
        ctx->written += (size_t)n;
    }

    uint64_t total = ctx->total_expected ? ctx->total_expected : resp_total_bytes(ctx->resp);
    report_progress("download", ctx->written, total, 10, &ctx->last_pct, &ctx->last_bytes);
    return 0;
}

/* Accept a full-width line whose newline did not fit in the destination. */
static int dl_state_readline(FILE *fp, char *dst, size_t size)
{
    if (!fgets(dst, (int)size, fp))
        return -1;
    if (!strchr(dst, '\n') && fgetc(fp) != '\n')
        return -1;
    dst[strcspn(dst, "\r\n")] = '\0';
    return 0;
}

/* .state: start URL, validator of the kept bytes, file size (0 = unknown), one per line */
static int dl_state_load(const char *state_path, char *url_out, size_t url_sz,
                         char *etag_out, size_t etag_sz, uint64_t *total_out)
{
    char line[32];
    int64_t total;
    FILE *fp = fopen(state_path, "r");

    url_out[0] = '\0';
    etag_out[0] = '\0';
    *total_out = 0;
    if (!fp)
        return -1;
    if (dl_state_readline(fp, url_out, url_sz) != 0 ||
        dl_state_readline(fp, etag_out, etag_sz) != 0) {
        fclose(fp);
        url_out[0] = '\0';
        return -1;
    }
    /* Older clients persisted only the URL and validator. */
    if (fgets(line, sizeof(line), fp)) {
        line[strcspn(line, "\r\n")] = '\0';
        if (parse_dec_u63(line, line + strlen(line), &total) == 0)
            *total_out = (uint64_t)total;
    }
    fclose(fp);
    return url_out[0] ? 0 : -1;
}

static void dl_state_save(const char *state_path, const char *url, const char *etag, uint64_t total)
{
    FILE *fp = fopen(state_path, "w");
    if (!fp)
        return;
    fprintf(fp, "%s\n%s\n%llu\n", url, etag ? etag : "", (unsigned long long)total);
    fflush(fp);
    fsync(fileno(fp));
    fclose(fp);
}

static int finish_download(const char *part_path, const char *out_path, const char *state_path)
{
    (void)unlink(out_path);
    if (rename(part_path, out_path) != 0) {
        fprintf(stderr, "[ota_client] rename(%s -> %s) failed (errno=%d)\n",
                part_path, out_path, errno);
        return -1;
    }
    unlink(state_path);
    return 0;
}

/*
 * Download to <out_path>.part, resumable across connections and runs. `pinned`:
 * the manifest fixes the package (SHA-256 or size), so a file that changes on
 * the server stops the download; otherwise the download restarts on the new
 * file. Like the --stream path, only connections that deliver nothing use up
 * --retries, and an error status from a redirect target re-requests start_url.
 */
static int download_file_resumable(const char *start_url,
                                   const char *out_path,
                                   uint64_t expected_size,
                                   int has_digest,
                                   const client_cfg_t *cfg)
{
    char cur_url[OTA_CLIENT_URL_MAX];
    char part_path[512];
    char state_path[512];
    char saved_url[OTA_CLIENT_URL_MAX];
    char saved_etag[OTA_CLIENT_VALIDATOR_MAX];
    uint64_t total = expected_size; /* size of the file being downloaded, 0 = not known yet */
    int pinned = expected_size > 0 || has_digest;
    int redirects = 0;

    if (strlen(start_url) >= sizeof(cur_url) ||
        snprintf(part_path, sizeof(part_path), "%s.part", out_path) >= (int)sizeof(part_path) ||
        snprintf(state_path, sizeof(state_path), "%s.state", out_path) >= (int)sizeof(state_path)) {
        fprintf(stderr, "[ota_client] path or URL too long\n");
        return -1;
    }
    strcpy(cur_url, start_url);

    saved_etag[0] = '\0';
    {
        struct stat st;
        uint64_t saved_total = 0;
        if (stat(part_path, &st) == 0) {
            if (dl_state_load(state_path, saved_url, sizeof(saved_url),
                              saved_etag, sizeof(saved_etag), &saved_total) != 0 ||
                strcmp(saved_url, start_url) != 0 ||
                (expected_size > 0 && !has_digest && !saved_etag[0]) ||
                (expected_size > 0 && saved_total > 0 && saved_total != expected_size)) {
                printf("[ota_client] discarding partial file without matching resume state\n");
                unlink(part_path);
                unlink(state_path);
                saved_etag[0] = '\0';
            } else if (total == 0) {
                total = saved_total;
            }
        }
    }

    for (int fails = 0, conns = 0; fails <= cfg->retries;) {
        struct stat st;
        uint64_t resume_off = 0;
        http_resp_hdr_t resp;
        file_dl_ctx_t fctx;
        int restart = 0;

        if (++conns > OTA_CLIENT_MAX_CONNS) {
            fprintf(stderr, "[ota_client] giving up after %d connections\n", conns - 1);
            break;
        }
        if (stat(part_path, &st) == 0 && st.st_size > 0) {
            resume_off = (uint64_t)st.st_size;
            if (total > 0 && resume_off > total) {
                unlink(part_path);
                unlink(state_path);
                saved_etag[0] = '\0';
                total = expected_size;
                resume_off = 0;
            }
        }

        if (resume_off > 0)
            printf("[ota_client] resuming download at byte %llu (retry %d/%d)\n",
                   (unsigned long long)resume_off, fails, cfg->retries);
        else
            printf("[ota_client] downloading %s -> %s (retry %d/%d)\n",
                   cur_url, part_path, fails, cfg->retries);

        dl_state_save(state_path, start_url, saved_etag, total);

        int fd = open(part_path, O_WRONLY | O_CREAT, 0644);
        if (fd < 0) {
            fprintf(stderr, "[ota_client] open(%s) failed (errno=%d)\n", part_path, errno);
            return -1;
        }
        if (lseek(fd, (off_t)resume_off, SEEK_SET) < 0) {
            close(fd);
            return -1;
        }

        memset(&fctx, 0, sizeof(fctx));
        fctx.fd = fd;
        fctx.written = resume_off;
        fctx.total_expected = total;
        fctx.resp = &resp;
        fctx.last_pct = -10;

        int rc = http_get_once(cur_url, resume_off, saved_etag[0] ? saved_etag : NULL,
                               total, cfg, &resp, on_file_chunk, &fctx);
        fsync(fd);
        close(fd);

        /* Redirects do not use up retries */
        int fr = (rc == 0) ? follow_redirect(cur_url, sizeof(cur_url), &resp, &redirects, cfg) : 0;
        if (fr < 0)
            return -1;
        if (fr > 0)
            continue;

        /* The server now serves a different file (validator or size changed) */
        if (rc == 0 && (resp.etag_mismatch || resp.total_mismatch)) {
            if (pinned) {
                if (resp.total_mismatch && resume_off == 0 && expected_size > 0)
                    fprintf(stderr, "[ota_client] package size on the server differs from the manifest; "
                            "re-run 'check'\n");
                else
                    fprintf(stderr, "[ota_client] package on the server changed during the download; "
                            "re-run 'check' for the current manifest\n");
                unlink(part_path);
                unlink(state_path);
                return -1;
            }
            printf("[ota_client] server resource changed; restarting download from byte 0\n");
            restart = 1;
        }

        /* 416: the local file is at or past the end; complete only at the exact size */
        if (!restart && rc == 0 && resp.status == 416 && resume_off > 0) {
            int validator_returned = saved_etag[0] &&
                (validator_is_etag(saved_etag) ? resp.etag[0] : resp.last_modified[0]);
            if (resp.content_range_total > 0 && resume_off == (uint64_t)resp.content_range_total &&
                (total == 0 || resume_off == total) &&
                (has_digest || validator_returned || (!expected_size && !saved_etag[0]))) {
                printf("[ota_client] download complete (%llu B, confirmed by the server)\n",
                       (unsigned long long)resume_off);
                return finish_download(part_path, out_path, state_path);
            }
            if (resp.content_range_total >= 0)
                printf("[ota_client] unexpected 416 at %llu B (server size %lld B); restarting download from byte 0\n",
                       (unsigned long long)resume_off, (long long)resp.content_range_total);
            else
                printf("[ota_client] unexpected 416 at %llu B (server size unknown); restarting download from byte 0\n",
                       (unsigned long long)resume_off);
            restart = 1;
        }

        /* Range ignored (200) or a 206 without a usable Content-Range */
        if (!restart && rc == 0 && ((resume_off > 0 && resp.status == 200) || resp.range_unusable)) {
            printf("[ota_client] server cannot resume this download; restarting from byte 0\n");
            restart = 1;
        }

        if (restart) {
            unlink(part_path);
            unlink(state_path);
            saved_etag[0] = '\0';
            total = expected_size;
            fails++;
            continue;
        }

        if (resp.status == 200 || resp.status == 206) {
            /* Remember the validator and size of the response whose bytes were kept */
            if (total == 0) {
                if (resp.content_range_total > 0)
                    total = (uint64_t)resp.content_range_total;
                else if (resp.status == 200 && !resp.chunked && resp.content_length > 0)
                    total = (uint64_t)resp.content_length;
            }
            if (resp_validator(&resp))
                snprintf(saved_etag, sizeof(saved_etag), "%s", resp_validator(&resp));
            dl_state_save(state_path, start_url, saved_etag, total);

            if (rc == 0 && (total ? fctx.written == total : resp.status == 200)) {
                if (finish_download(part_path, out_path, state_path) != 0)
                    return -1;
                printf("[ota_client] download complete (%llu B)\n",
                       (unsigned long long)fctx.written);
                return 0;
            }
        }

        if (fctx.written > resume_off) {
            fails = 0; /* progress: resume at once */
            continue;
        }

        /* An error status from a redirect target (e.g. an expired signed URL):
         * go back through the original URL on the next attempt */
        if (rc == 0 && resp.status >= 400 && strcmp(cur_url, start_url) != 0) {
            printf("[ota_client] %s returned %d; re-requesting the original URL\n", cur_url, resp.status);
            strcpy(cur_url, start_url);
            redirects = 0;
        }

        if (fails < cfg->retries) {
            unsigned int delay = 1u << (fails > 4 ? 4 : fails);
            printf("[ota_client] download interrupted at %llu B (http=%d), retrying in %us...\n",
                   (unsigned long long)fctx.written, resp.status, delay);
            sleep(delay);
        }
        fails++;
    }

    fprintf(stderr, "[ota_client] download failed (retries=%d)\n", cfg->retries);
    return -1;
}

/* ==================== Commit Result Reporting ==================== */

static int report_commit(const char *what, k230_ota_err_t err, const k230_ota_commit_result_t *res)
{
    if (err != K230_OTA_OK) {
        fprintf(stderr, "[ota_client] %s failed: %s (%d)\n", what, k230_ota_err_str(err), err);
        return -1;
    }
    if (res->flags & K230_OTA_RESULT_FLAG_FS_STAGED)
        printf("[ota_client] FS overlay staged for first boot of slot %c\n", res->target_slot ? 'B' : 'A');
    if (res->flags & K230_OTA_RESULT_FLAG_SPL_SKIPPED)
        printf("[ota_client] warning: package SPL differs from the installed one and was skipped "
               "(use --allow-spl to update it)\n");
    if (res->flags & K230_OTA_RESULT_FLAG_LEGACY_META)
        printf("[ota_client] warning: SPL predates OTA v2: slot %c boots without trial/rollback protection\n",
               res->target_slot ? 'B' : 'A');
    printf("[ota_client] OTA committed to slot %c (new fw_version=%u)\n",
           res->target_slot ? 'B' : 'A', res->new_fw_version);
    return 0;
}

/* ==================== Direct-to-Flash HTTP Stream ==================== */

static int validate_sha256_hex(const char *expected_hex);

typedef struct {
    k230_ota_opts_t        opts;
    k230_ota_t            *ota;
    k230_ota_err_t         err;
    uint64_t               written;
    uint64_t               total_expected;
    const http_resp_hdr_t *resp;
    int                    last_pct;
    uint64_t               last_bytes;
    int                    check_sha;
    mbedtls_sha256_context sha;
} stream_ctx_t;

static void stream_ctx_reset(stream_ctx_t *ctx)
{
    if (ctx->ota) {
        k230_ota_abort(ctx->ota);
        ctx->ota = NULL;
    }
    ctx->err = K230_OTA_OK;
    ctx->written = 0;
    ctx->last_pct = -20;
    ctx->last_bytes = 0;
    if (ctx->check_sha) {
        mbedtls_sha256_free(&ctx->sha);
        mbedtls_sha256_init(&ctx->sha);
        mbedtls_sha256_starts(&ctx->sha, 0);
    }
}

static int on_stream_chunk(const uint8_t *data, size_t len, void *vctx)
{
    stream_ctx_t *ctx = (stream_ctx_t *)vctx;
    if (!ctx->ota) {
        ctx->ota = k230_ota_begin(&ctx->opts, &ctx->err);
        if (!ctx->ota) {
            fprintf(stderr, "[ota_client] k230_ota_begin failed: %s (%d)\n",
                    k230_ota_err_str(ctx->err), ctx->err);
            return -1;
        }
    }
    ctx->err = k230_ota_write(ctx->ota, data, len);
    if (ctx->err != K230_OTA_OK) {
        fprintf(stderr, "[ota_client] k230_ota_write failed: %s (%d)\n",
                k230_ota_err_str(ctx->err), ctx->err);
        return -1;
    }
    if (ctx->check_sha)
        mbedtls_sha256_update(&ctx->sha, data, len);
    ctx->written += len;
    uint64_t total = ctx->total_expected ? ctx->total_expected : resp_total_bytes(ctx->resp);
    report_progress("streaming", ctx->written, total, 20, &ctx->last_pct, &ctx->last_bytes);
    return 0;
}

static int apply_direct_stream(const char *url,
                               uint64_t expected_size,
                               const char *expected_sha256,
                               const client_cfg_t *cfg)
{
    k230_ota_err_t err = K230_OTA_OK;
    k230_ota_commit_result_t res;
    http_resp_hdr_t resp;
    stream_ctx_t sctx;
    char cur_url[OTA_CLIENT_URL_MAX];
    char validator[OTA_CLIENT_VALIDATOR_MAX];
    int redirects = 0;
    int complete = 0;
    int ret = -1;

    if (expected_sha256 && expected_sha256[0] && validate_sha256_hex(expected_sha256) != 0)
        return -1;

    memset(&sctx, 0, sizeof(sctx));
    sctx.opts = cfg->ota_opts;
    if (expected_size > 0 && sctx.opts.total_size == 0)
        sctx.opts.total_size = expected_size;
    sctx.total_expected = expected_size;
    sctx.resp = &resp;
    sctx.last_pct = -20;
    sctx.check_sha = (expected_sha256 && expected_sha256[0]) ? 1 : 0;
    if (sctx.check_sha) {
        mbedtls_sha256_init(&sctx.sha);
        mbedtls_sha256_starts(&sctx.sha, 0);
    }
    validator[0] = '\0';

    if (snprintf(cur_url, sizeof(cur_url), "%s", url) >= (int)sizeof(cur_url)) {
        fprintf(stderr, "[ota_client] URL too long (max %zu B)\n", sizeof(cur_url) - 1);
        goto out;
    }

    /*
     * `fails` counts consecutive connections that delivered nothing; only those
     * use up --retries (a server that caps each 206, or a link that keeps
     * dropping while advancing, still completes). `conns` bounds the total.
     */
    for (int fails = 0, conns = 0; fails <= cfg->retries;) {
        uint64_t resume_off = sctx.written;
        int restart = 0;

        if (++conns > OTA_CLIENT_MAX_CONNS) {
            fprintf(stderr, "[ota_client] giving up after %d connections\n", conns - 1);
            break;
        }
        if (resume_off > 0)
            printf("[ota_client] resuming stream at byte %llu (retry %d/%d)\n",
                   (unsigned long long)resume_off, fails, cfg->retries);
        else
            printf("[ota_client] streaming directly to flash: %s (retry %d/%d)\n",
                   cur_url, fails, cfg->retries);

        int rc = http_get_once(cur_url, resume_off, validator[0] ? validator : NULL,
                               sctx.total_expected, cfg, &resp, on_stream_chunk, &sctx);

        /* Handle redirects without consuming retries */
        int fr = (rc == 0) ? follow_redirect(cur_url, sizeof(cur_url), &resp, &redirects, cfg) : 0;
        if (fr < 0)
            goto out;
        if (fr > 0)
            continue;

        /* Never retry device-side OTA failures (bad sig, board mismatch, no space, etc.) */
        if (sctx.err != K230_OTA_OK) {
            fprintf(stderr, "[ota_client] stream aborted by OTA device: %s (%d)\n",
                    k230_ota_err_str(sctx.err), sctx.err);
            goto out;
        }

        /* The server now serves a different file (validator or size changed).
         * With a manifest hash the new bytes cannot match it: stop instead of
         * rewriting the slot. Without one, start over on the new file. */
        if (rc == 0 && (resp.etag_mismatch || resp.total_mismatch)) {
            if (sctx.check_sha || expected_size > 0) {
                fprintf(stderr, "[ota_client] package on the server changed during the download; "
                        "re-run 'check' for the current manifest\n");
                goto out;
            }
            printf("[ota_client] server resource changed; restarting stream from byte 0\n");
            restart = 1;
        }

        /* 416: our offset is at or past the end; complete only at the exact size */
        if (!restart && rc == 0 && resp.status == 416 && resume_off > 0) {
            if (resp.content_range_total > 0 && resume_off == (uint64_t)resp.content_range_total &&
                (sctx.total_expected == 0 || resume_off == sctx.total_expected)) {
                complete = 1;
                break;
            }
            printf("[ota_client] unexpected 416 at %llu B; restarting stream from byte 0\n",
                   (unsigned long long)resume_off);
            restart = 1;
        }

        /* Range ignored (200) or a 206 without a usable Content-Range */
        if (!restart && rc == 0 && ((resume_off > 0 && resp.status == 200) || resp.range_unusable)) {
            printf("[ota_client] server cannot resume this download; restarting stream from byte 0\n");
            restart = 1;
        }

        if (restart) {
            stream_ctx_reset(&sctx);
            validator[0] = '\0';
            sctx.total_expected = expected_size; /* the size learned from the old file no longer applies */
            fails++;
            continue;
        }

        /* Remember the validator of the response whose bytes were streamed */
        if ((resp.status == 200 || resp.status == 206) && resp_validator(&resp))
            snprintf(validator, sizeof(validator), "%s", resp_validator(&resp));

        uint64_t final_total = 0;
        if (resp.status == 200 || resp.status == 206) {
            if (resp.content_range_total > 0)
                final_total = (uint64_t)resp.content_range_total;
            else if (resp.status == 200 && !resp.chunked && resp.content_length > 0)
                final_total = (uint64_t)resp.content_length;
        }
        if (final_total == 0)
            final_total = sctx.total_expected;

        if (final_total > 0 && sctx.total_expected == 0)
            sctx.total_expected = final_total;

        if (rc == 0 && (resp.status == 200 || resp.status == 206)) {
            if (final_total ? sctx.written == final_total : resp.status == 200) {
                complete = 1;
                break;
            }
        }

        if (sctx.written > resume_off) {
            fails = 0; /* progress: resume at once */
            continue;
        }

        /* An error status from a redirect target (e.g. an expired signed URL):
         * go back through the original URL on the next attempt */
        if (rc == 0 && resp.status >= 400 && strcmp(cur_url, url) != 0) {
            printf("[ota_client] %s returned %d; re-requesting %s\n", cur_url, resp.status, url);
            snprintf(cur_url, sizeof(cur_url), "%s", url);
            redirects = 0;
        }

        if (fails < cfg->retries) {
            unsigned int delay = 1u << (fails > 4 ? 4 : fails);
            printf("[ota_client] stream interrupted at %llu B (http=%d), retrying in %us...\n",
                   (unsigned long long)sctx.written, resp.status, delay);
            sleep(delay);
        }
        fails++;
    }

    if (!complete || !sctx.ota || sctx.err != K230_OTA_OK) {
        fprintf(stderr, "[ota_client] stream failed (retries=%d, written=%llu B, ota=%s)\n",
                cfg->retries, (unsigned long long)sctx.written, k230_ota_err_str(sctx.err));
        goto out;
    }

    if (sctx.check_sha) {
        unsigned char digest[32];
        char hex[65];
        mbedtls_sha256_finish(&sctx.sha, digest);
        for (int i = 0; i < 32; i++)
            snprintf(hex + i * 2, 3, "%02x", digest[i]);
        if (strcasecmp(hex, expected_sha256) != 0) {
            fprintf(stderr, "[ota_client] streamed package SHA-256 mismatch!\n"
                    "  expected: %s\n  actual  : %s\n", expected_sha256, hex);
            goto out;
        }
        printf("[ota_client] streamed package SHA-256 verified OK\n");
    }

    err = k230_ota_commit(sctx.ota, &res);
    ret = report_commit("streamed commit", err, &res);

out:
    if (sctx.ota)
        k230_ota_abort(sctx.ota);
    if (sctx.check_sha)
        mbedtls_sha256_free(&sctx.sha);
    return ret;
}

/* ==================== SHA-256 & JSON Manifest Helpers ==================== */

static int validate_sha256_hex(const char *expected_hex)
{
    size_t len = strlen(expected_hex);
    if (len != 64) {
        fprintf(stderr, "[ota_client] invalid manifest sha256 length (%zu, expected 64)\n", len);
        return -1;
    }
    for (size_t i = 0; i < 64; i++) {
        unsigned char c = (unsigned char)expected_hex[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) {
            fprintf(stderr, "[ota_client] invalid manifest sha256 character at index %zu\n", i);
            return -1;
        }
    }
    return 0;
}

static int verify_local_file_sha256_hex(const char *path, const char *expected_hex)
{
    if (!expected_hex || expected_hex[0] == '\0')
        return 0;
    if (validate_sha256_hex(expected_hex) != 0)
        return -1;

    int fd = open(path, O_RDONLY, 0);
    if (fd < 0)
        return -1;

    uint8_t *buf = (uint8_t *)calloc(1, OTA_CLIENT_IO_BUF_SIZE);
    if (!buf) {
        close(fd);
        return -1;
    }

    mbedtls_sha256_context sha;
    unsigned char digest[32];
    char hex[65];
    ssize_t n;

    mbedtls_sha256_init(&sha);
    mbedtls_sha256_starts(&sha, 0);
    while ((n = read(fd, buf, OTA_CLIENT_IO_BUF_SIZE)) > 0)
        mbedtls_sha256_update(&sha, buf, (size_t)n);
    mbedtls_sha256_finish(&sha, digest);
    mbedtls_sha256_free(&sha);
    free(buf);
    close(fd);

    if (n < 0)
        return -1;
    for (int i = 0; i < 32; i++)
        snprintf(hex + i * 2, 3, "%02x", digest[i]);

    if (strcasecmp(hex, expected_hex) != 0) {
        fprintf(stderr, "[ota_client] SHA-256 mismatch!\n  expected: %s\n  actual  : %s\n",
                expected_hex, hex);
        return -1;
    }
    printf("[ota_client] downloaded package SHA-256 verified OK\n");
    return 0;
}

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} mem_buf_t;

static int on_mem_chunk(const uint8_t *data, size_t len, void *vctx)
{
    mem_buf_t *m = (mem_buf_t *)vctx;
    if (m->len + len + 1 > m->cap) {
        size_t new_cap = (m->cap == 0) ? 4096 : m->cap * 2;
        while (new_cap < m->len + len + 1)
            new_cap *= 2;
        if (new_cap > 256 * 1024)
            return -1;
        char *p = (char *)realloc(m->data, new_cap);
        if (!p)
            return -1;
        m->data = p;
        m->cap = new_cap;
    }
    memcpy(m->data + m->len, data, len);
    m->len += len;
    m->data[m->len] = '\0';
    return 0;
}

static int fetch_json_manifest(const char *url, const client_cfg_t *cfg, cJSON **out_json)
{
    http_resp_hdr_t resp;
    mem_buf_t mem = { 0 };
    char cur_url[OTA_CLIENT_URL_MAX];
    int redirects = 0;

    if (snprintf(cur_url, sizeof(cur_url), "%s", url) >= (int)sizeof(cur_url)) {
        fprintf(stderr, "[ota_client] manifest URL too long (max %zu B)\n", sizeof(cur_url) - 1);
        return -1;
    }
    for (;;) {
        free(mem.data);
        memset(&mem, 0, sizeof(mem));
        int rc = http_get_once(cur_url, 0, NULL, 0, cfg, &resp, on_mem_chunk, &mem);
        int fr = (rc == 0) ? follow_redirect(cur_url, sizeof(cur_url), &resp, &redirects, cfg) : 0;
        if (fr > 0)
            continue;
        if (fr < 0 || rc != 0 || resp.status != 200 || !mem.data) {
            if (fr == 0)
                fprintf(stderr, "[ota_client] fetch manifest failed (rc=%d http=%d)\n", rc, resp.status);
            free(mem.data);
            return -1;
        }
        *out_json = cJSON_Parse(mem.data);
        free(mem.data);
        if (!*out_json) {
            fprintf(stderr, "[ota_client] invalid JSON manifest\n");
            return -1;
        }
        return 0;
    }
}

/* ==================== High-Level Commands ==================== */

static int on_flash_progress(const k230_ota_progress_t *prog, void *user_data)
{
    int *last = (int *)user_data;
    if (prog->total_size == 0)
        return 0;
    int pct = (int)((prog->bytes_received * 100ULL) / prog->total_size);
    if (pct >= *last + 20 || pct == 100) {
        *last = pct;
        printf("[ota_client] flashing %d%% (%llu/%llu B)\n",
               pct, (unsigned long long)prog->bytes_received,
               (unsigned long long)prog->total_size);
    }
    return 0; /* nonzero cancels the update */
}

static int apply_package_url(const char *pkg_url,
                             uint64_t expected_size,
                             const char *expected_sha256,
                             client_cfg_t *cfg)
{
    if (cfg->pubkey_path) {
        k230_ota_err_t perr = k230_ota_set_pubkey_file(cfg->pubkey_algo, cfg->pubkey_path);
        if (perr == K230_OTA_ERR_BUSY) {
            /* One-shot latch: a key is compiled in or was installed earlier
             * this boot. Still insist on a signature verified by that key. */
            printf("[ota_client] verification key already fixed for this boot; using it\n");
        } else if (perr != K230_OTA_OK) {
            fprintf(stderr, "[ota_client] set_pubkey failed: %s (%d)\n",
                    k230_ota_err_str(perr), perr);
            return -1;
        }
        cfg->ota_opts.flags |= K230_OTA_FLAG_REQUIRE_SIG;
    }

    if (cfg->stream_direct) {
        if (apply_direct_stream(pkg_url, expected_size, expected_sha256, cfg) != 0)
            return -1;
    } else {
        int has_digest = expected_sha256 && expected_sha256[0];
        if (download_file_resumable(pkg_url, cfg->out_path, expected_size, has_digest, cfg) != 0)
            return -1;
        if (expected_sha256 && verify_local_file_sha256_hex(cfg->out_path, expected_sha256) != 0) {
            unlink(cfg->out_path);
            return -1;
        }

        int last_pct = -20;
        k230_ota_opts_t opts = cfg->ota_opts;
        if (expected_size)
            opts.total_size = expected_size;
        k230_ota_commit_result_t res;
        k230_ota_err_t err = k230_ota_apply_file(cfg->out_path, 64 * 1024, &opts,
                                                 on_flash_progress, &last_pct, &res);
        if (report_commit("apply_file", err, &res) != 0)
            return -1;
        unlink(cfg->out_path);
    }

    if (cfg->auto_reboot) {
        printf("[ota_client] rebooting into the updated slot...\n");
        k230_ota_err_t rerr = k230_ota_reboot();
        if (rerr != K230_OTA_OK)
            fprintf(stderr, "[ota_client] reboot failed: %s (%d)\n", k230_ota_err_str(rerr), rerr);
        return rerr == K230_OTA_OK ? 0 : -1;
    }
    return 0;
}

static int parse_sig_algo(const char *s, k230_ota_sig_algo_t *out)
{
    if (strcmp(s, "none") == 0)        { *out = K230_OTA_SIG_NONE; return 0; }
    if (strcmp(s, "ecdsa-p256") == 0)  { *out = K230_OTA_SIG_ECDSA_P256; return 0; }
    if (strcmp(s, "rsa2048-pss") == 0) { *out = K230_OTA_SIG_RSA2048_PSS; return 0; }
    if (strcmp(s, "sm2") == 0)         { *out = K230_OTA_SIG_SM2; return 0; }
    return -1;
}

static void print_usage(const char *prog)
{
    printf("K230 OTA v2 HTTP(S) Client\n");
    printf("Usage:\n");
    printf("  %s check  <manifest_url> [options]\n", prog);
    printf("  %s update <manifest_url> [options]\n", prog);
    printf("  %s fetch  <package_url>  [options]\n", prog);
    printf("  %s info | confirm | rollback | fs-recover\n", prog);
    printf("\nOptions:\n");
    printf("  --out <path>            Local staging file (default: %s)\n", OTA_CLIENT_DEFAULT_OUT);
    printf("  --stream                Stream HTTP(S) body directly to flash (resumable, no local file)\n");
    printf("  --fs-low-space          Stage FS overlays in RAM and apply in-place (no .ota/backup)\n");
    printf("  --ca-cert <pem>         CA certificate PEM (required for HTTPS)\n");
    printf("  --insecure              HTTPS without certificate verification, and allow HTTPS -> HTTP\n");
    printf("                          redirects (development only)\n");
    printf("  --retries <n>           Consecutive failed retries (default: %d, max %d)\n",
           OTA_CLIENT_DEFAULT_RETRIES, OTA_CLIENT_MAX_RETRIES);
    printf("  --timeout <seconds>     TCP connect and per-I/O timeout (default: %d, max: 300)\n",
           OTA_CLIENT_DEFAULT_TIMEOUT);
    printf("                          At most %d connections per download, including redirects and resumes\n",
           OTA_CLIENT_MAX_CONNS);
    printf("  --pubkey <algo> <file>  Install verification key (ecdsa-p256|rsa2048-pss|sm2; once per\n");
    printf("                          boot) and require a signed package\n");
    printf("  --require-sig           Require a signed .kota package\n");
    printf("  --allow-spl             Allow SPL update if changed\n");
    printf("  --force                 Apply even if manifest version <= current\n");
    printf("  --reboot                Reboot automatically after commit\n");
}

/* A JSON number that must be an integer in [0, max] (max <= 2^53); -1 otherwise */
static int json_get_uint(const cJSON *j, uint64_t max, uint64_t *out)
{
    double d;
    uint64_t v;

    if (!cJSON_IsNumber(j))
        return -1;
    d = j->valuedouble;
    if (!(d >= 0.0) || d > (double)max)
        return -1;
    v = (uint64_t)d;
    if ((double)v != d)
        return -1; /* fractional */
    *out = v;
    return 0;
}

static int cmd_info(void)
{
    k230_ota_info_t info;
    k230_ota_err_t err = k230_ota_get_info(&info);
    if (err != K230_OTA_OK) {
        fprintf(stderr, "[ota_client] get_info failed: %s\n", k230_ota_err_str(err));
        return -1;
    }
    uint8_t booted = info.booted_slot & 1, preferred = info.preferred_slot & 1;
    /* Confirmed: GOOD slot and not an unsettled FS-only trial boot (as ota.info() in modota.c) */
    int confirmed = info.slots[booted].state == K230_OTA_SLOT_GOOD &&
                    (info.fs_flags & K230_OTA_INFO_FLAG_FS_TRIAL_BOOT) == 0;
    /* Legacy SPL has no TRIAL state: a committed update shows as a GOOD preferred slot */
    int pending = preferred != booted &&
                  (info.slots[preferred].state == K230_OTA_SLOT_TRIAL ||
                   (info.legacy_spl && info.slots[preferred].state == K230_OTA_SLOT_GOOD));
    printf("Slot %c active (ver=%u, min_rb=%u, seq=%llu, %s)%s%s%s%s\n",
           booted ? 'B' : 'A',
           info.slots[booted].fw_version,
           info.min_rollback_index,
           (unsigned long long)info.meta_seq,
           confirmed ? "confirmed" : "NOT confirmed",
           (info.fs_flags & K230_OTA_INFO_FLAG_FS_TRIAL_BOOT) ? ", FS-only update on trial" : "",
           (info.fs_flags & K230_OTA_INFO_FLAG_FS_REVERT) ? ", FS revert pending" : "",
           pending ? ", update pending reboot" : "",
           info.legacy_spl ? ", legacy SPL (no rollback)" : "");
    return 0;
}

int main(int argc, char *argv[])
{
    client_cfg_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.retries = OTA_CLIENT_DEFAULT_RETRIES;
    cfg.timeout_sec = OTA_CLIENT_DEFAULT_TIMEOUT;
    cfg.out_path = OTA_CLIENT_DEFAULT_OUT;

    if (argc < 2 || strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0) {
        print_usage(argv[0]);
        return 0;
    }

    const char *cmd = argv[1];
    int no_arg_cmd = strcmp(cmd, "fs-recover") == 0 || strcmp(cmd, "info") == 0 ||
                     strcmp(cmd, "confirm") == 0 || strcmp(cmd, "rollback") == 0;
    int url_cmd = strcmp(cmd, "check") == 0 || strcmp(cmd, "update") == 0 || strcmp(cmd, "fetch") == 0;
    if (!no_arg_cmd && !url_cmd) {
        fprintf(stderr, "[ota_client] unknown command: %s\n", cmd);
        print_usage(argv[0]);
        return -1;
    }
    if (no_arg_cmd && argc > 2) {
        fprintf(stderr, "[ota_client] '%s' takes no arguments (got '%s')\n", cmd, argv[2]);
        return -1;
    }

    if (strcmp(cmd, "fs-recover") == 0) {
        k230_ota_err_t rec = k230_ota_fs_recover();
        if (rec != K230_OTA_OK && rec != K230_OTA_ERR_UNSUPPORTED)
            fprintf(stderr, "[ota_client] fs_recover: %s (%d)\n", k230_ota_err_str(rec), rec);
        return (rec == K230_OTA_OK) ? 0 : -1;
    }
    if (strcmp(cmd, "info") == 0)
        return cmd_info();
    if (strcmp(cmd, "confirm") == 0) {
        k230_ota_err_t err = k230_ota_confirm_boot();
        printf("[ota_client] confirm: %s (%d)\n", k230_ota_err_str(err), err);
        return (err == K230_OTA_OK) ? 0 : -1;
    }
    if (strcmp(cmd, "rollback") == 0) {
        k230_ota_err_t err = k230_ota_rollback();
        printf("[ota_client] rollback: %s (%d)\n", k230_ota_err_str(err), err);
        return (err == K230_OTA_OK) ? 0 : -1;
    }

    if (argc < 3 || strncmp(argv[2], "--", 2) == 0) {
        fprintf(stderr, "[ota_client] '%s' needs a URL before the options\n", cmd);
        print_usage(argv[0]);
        return -1;
    }
    const char *url = argv[2];

    for (int i = 3; i < argc; i++) {
        const char *opt = argv[i];
        int nval = (strcmp(opt, "--out") == 0 || strcmp(opt, "--ca-cert") == 0 ||
                    strcmp(opt, "--retries") == 0 || strcmp(opt, "--timeout") == 0) ? 1 :
                   (strcmp(opt, "--pubkey") == 0) ? 2 : 0;
        if (i + nval >= argc) {
            fprintf(stderr, "[ota_client] option %s needs %d value%s\n", opt, nval, nval > 1 ? "s" : "");
            return -1;
        }
        if (strcmp(opt, "--out") == 0) {
            cfg.out_path = argv[++i];
        } else if (strcmp(opt, "--stream") == 0) {
            cfg.stream_direct = 1;
        } else if (strcmp(opt, "--fs-low-space") == 0) {
            cfg.ota_opts.flags |= K230_OTA_FLAG_FS_LOW_SPACE;
        } else if (strcmp(opt, "--ca-cert") == 0) {
            cfg.ca_cert_path = argv[++i];
        } else if (strcmp(opt, "--insecure") == 0) {
            cfg.insecure = 1;
        } else if (strcmp(opt, "--retries") == 0) {
            const char *v = argv[++i];
            int64_t n;
            if (parse_dec_u63(v, v + strlen(v), &n) != 0 || n > OTA_CLIENT_MAX_RETRIES) {
                fprintf(stderr, "[ota_client] --retries must be an integer 0..%d (got '%s')\n",
                        OTA_CLIENT_MAX_RETRIES, v);
                return -1;
            }
            cfg.retries = (int)n;
        } else if (strcmp(opt, "--timeout") == 0) {
            const char *v = argv[++i];
            int64_t n;
            if (parse_dec_u63(v, v + strlen(v), &n) != 0 || n < 1 || n > 300) {
                fprintf(stderr, "[ota_client] --timeout must be an integer 1..300 (got '%s')\n", v);
                return -1;
            }
            cfg.timeout_sec = (int)n;
        } else if (strcmp(opt, "--pubkey") == 0) {
            if (parse_sig_algo(argv[i + 1], &cfg.pubkey_algo) != 0 || cfg.pubkey_algo == K230_OTA_SIG_NONE) {
                fprintf(stderr, "[ota_client] unknown sig algo: %s\n", argv[i + 1]);
                return -1;
            }
            cfg.pubkey_path = argv[i + 2];
            i += 2;
        } else if (strcmp(opt, "--require-sig") == 0) {
            cfg.ota_opts.flags |= K230_OTA_FLAG_REQUIRE_SIG;
        } else if (strcmp(opt, "--allow-spl") == 0) {
            cfg.ota_opts.flags |= K230_OTA_FLAG_ALLOW_SPL;
        } else if (strcmp(opt, "--force") == 0) {
            cfg.force_update = 1;
        } else if (strcmp(opt, "--reboot") == 0) {
            cfg.auto_reboot = 1;
        } else {
            fprintf(stderr, "[ota_client] unknown option or extra argument: %s\n", opt);
            return -1;
        }
    }

    if (strcmp(cmd, "fetch") == 0) {
        if (strncmp(url, "http://", 7) == 0 &&
            !(cfg.ota_opts.flags & K230_OTA_FLAG_REQUIRE_SIG) && !cfg.pubkey_path)
            fprintf(stderr, "[ota_client] WARNING: HTTP fetch has no manifest digest; "
                    "use --require-sig with a provisioned device key or --pubkey\n");
        (void)k230_ota_fs_recover();
        return apply_package_url(url, 0, NULL, &cfg);
    }

    /* check | update */
    cJSON *root = NULL;
    if (fetch_json_manifest(url, &cfg, &root) != 0)
        return -1;

    cJSON *j_ver = cJSON_GetObjectItemCaseSensitive(root, "version");
    cJSON *j_str = cJSON_GetObjectItemCaseSensitive(root, "ver_str");
    cJSON *j_url = cJSON_GetObjectItemCaseSensitive(root, "url");
    cJSON *j_sha = cJSON_GetObjectItemCaseSensitive(root, "sha256");
    cJSON *j_sz  = cJSON_GetObjectItemCaseSensitive(root, "size");
    uint64_t ver64 = 0, pkg_sz = 0;

    if (!cJSON_IsNumber(j_ver) || !cJSON_IsString(j_url)) {
        fprintf(stderr, "[ota_client] manifest missing required 'version' or 'url'\n");
        cJSON_Delete(root);
        return -1;
    }
    if (json_get_uint(j_ver, UINT32_MAX, &ver64) != 0) {
        fprintf(stderr, "[ota_client] manifest 'version' must be an integer 0..%u\n", UINT32_MAX);
        cJSON_Delete(root);
        return -1;
    }
    if (j_sz && !cJSON_IsNull(j_sz) && json_get_uint(j_sz, 1ULL << 53, &pkg_sz) != 0) {
        fprintf(stderr, "[ota_client] manifest 'size' must be a non-negative integer\n");
        cJSON_Delete(root);
        return -1;
    }
    if (cJSON_IsNumber(j_sz) && pkg_sz == 0) {
        fprintf(stderr, "[ota_client] manifest 'size' must be positive when supplied\n");
        cJSON_Delete(root);
        return -1;
    }

    const char *sha_str = NULL;
    if (j_sha && !cJSON_IsNull(j_sha)) {
        if (!cJSON_IsString(j_sha)) {
            fprintf(stderr, "[ota_client] manifest 'sha256' must be a string\n");
            cJSON_Delete(root);
            return -1;
        }
        sha_str = j_sha->valuestring;
        if (validate_sha256_hex(sha_str) != 0) {
            cJSON_Delete(root);
            return -1;
        }
    }

    k230_ota_info_t info;
    uint32_t cur_ver = 0;
    if (k230_ota_get_info(&info) == K230_OTA_OK)
        cur_ver = info.slots[info.booted_slot & 1].fw_version;

    uint32_t new_ver = (uint32_t)ver64;
    const char *ver_str = cJSON_IsString(j_str) ? j_str->valuestring : "";

    printf("[ota_client] current version=%u, server version=%u ('%s') size=%llu B\n",
           cur_ver, new_ver, ver_str, (unsigned long long)pkg_sz);
    printf("[ota_client] package url: %s\n", j_url->valuestring);

    int update_avail = (new_ver > cur_ver);
    if (strcmp(cmd, "check") == 0) {
        printf("[ota_client] update_available=%s\n", update_avail ? "yes" : "no");
        cJSON_Delete(root);
        return 0;
    }

    if (!update_avail && !cfg.force_update) {
        printf("[ota_client] already up to date (use --force to reinstall)\n");
        cJSON_Delete(root);
        return 0;
    }

    /* A manifest fetched over HTTPS that points at a plain-HTTP package: only
     * its SHA-256 still protects the bytes (same rule as redirects) */
    if (strncmp(url, "https://", 8) == 0 && strncmp(j_url->valuestring, "https://", 8) != 0) {
        if (!sha_str && !cfg.insecure) {
            fprintf(stderr, "[ota_client] refusing plain-HTTP package URL from an HTTPS manifest without "
                    "a 'sha256' pin (--insecure allows it, development only)\n");
            cJSON_Delete(root);
            return -1;
        }
        printf("[ota_client] warning: package is downloaded over plain HTTP%s\n",
               sha_str ? "; integrity relies on the manifest SHA-256" : "");
    }

    (void)k230_ota_fs_recover();
    int rc = apply_package_url(j_url->valuestring, pkg_sz, sha_str, &cfg);
    cJSON_Delete(root);
    return rc;
}
