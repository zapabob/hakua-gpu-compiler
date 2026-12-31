#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <direct.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DAEMON_MAGIC 0x47505543u /* "GPUC" */
#define DCMD_COMPILE 1u
#define DCMD_STOP    2u

static const char *const ENV_KEYS[] = {
    "GPUCC_TRACE",
    "GPUCC_NO_PCH",
    "GPUCC_MAX_PCHS",
    "GPUCC_NO_COMP_PCH",
    "GPUCC_KEEP_ASM",
    "GPUCC_NO_INPROC_ASM",
    "GPUCC_NO_TAIL_SCHED",
    "GPUCC_DISK_THREADS",
    "GPUCC_PARSE_MAX_WORKERS",
    "GPUCC_PARSE_LPW",
    "GPUCC_INCLUDE_DIR",
    "GPUCC_MULTI_GPU",
    "GPUCC_P2P",
    "GPUCC_FULL_CORES",
};

typedef struct {
    uint8_t *data;
    size_t   len;
    size_t   cap;
    int      heap;
} Buf;

static int buf_reserve(Buf *b, size_t extra) {
    if (b->len + extra <= b->cap) return 1;
    size_t ncap = b->cap ? b->cap * 2 : 4096;
    while (ncap < b->len + extra) ncap *= 2;
    uint8_t *p = b->heap ? (uint8_t *)realloc(b->data, ncap) : (uint8_t *)malloc(ncap);
    if (!p) return 0;
    if (!b->heap && b->len > 0) memcpy(p, b->data, b->len);
    b->data = p;
    b->cap = ncap;
    b->heap = 1;
    return 1;
}

static int buf_u32(Buf *b, uint32_t v) {
    if (!buf_reserve(b, 4)) return 0;
    uint8_t *p = b->data + b->len;
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
    b->len += 4;
    return 1;
}

static int buf_str(Buf *b, const char *s, size_t n) {
    if (!buf_u32(b, (uint32_t)n)) return 0;
    if (n > 0) {
        if (!buf_reserve(b, n)) return 0;
        memcpy(b->data + b->len, s, n);
        b->len += n;
    }
    return 1;
}

static int write_all_handle(HANDLE h, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < n) {
        DWORD chunk = (DWORD)((n - done) > (1u << 20) ? (1u << 20) : (n - done));
        DWORD written = 0;
        if (!WriteFile(h, p + done, chunk, &written, NULL) || written == 0) return 0;
        done += written;
    }
    return 1;
}

static int read_all_handle(HANDLE h, void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < n) {
        DWORD chunk = (DWORD)((n - done) > (1u << 20) ? (1u << 20) : (n - done));
        DWORD got = 0;
        if (!ReadFile(h, p + done, chunk, &got, NULL) || got == 0) return 0;
        done += got;
    }
    return 1;
}

static int read_u32_handle(HANDLE h, uint32_t *out) {
    uint8_t t[4];
    if (!read_all_handle(h, t, 4)) return 0;
    *out = (uint32_t)t[0] | ((uint32_t)t[1] << 8) | ((uint32_t)t[2] << 16) | ((uint32_t)t[3] << 24);
    return 1;
}

static void normalize_pipe_name(const char *raw, char *out, size_t cap) {
    if (strncmp(raw, "\\\\.\\pipe\\", 9) == 0) {
        snprintf(out, cap, "%s", raw);
        return;
    }
    size_t pos = (size_t)snprintf(out, cap, "\\\\.\\pipe\\");
    for (size_t i = 0; raw[i] && pos + 1 < cap; ++i) {
        unsigned char c = (unsigned char)raw[i];
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.') {
            out[pos++] = (char)c;
        } else {
            out[pos++] = '_';
        }
    }
    out[pos] = '\0';
}

static HANDLE connect_pipe(const char *pipe_name) {
    for (int attempt = 0; attempt < 5; ++attempt) {
        HANDLE h = CreateFileA(pipe_name, GENERIC_READ | GENERIC_WRITE, 0, NULL, OPEN_EXISTING, 0, NULL);
        if (h != INVALID_HANDLE_VALUE) return h;
        if (GetLastError() == ERROR_PIPE_BUSY) {
            if (!WaitNamedPipeA(pipe_name, 5000)) return INVALID_HANDLE_VALUE;
            continue;
        }
        return INVALID_HANDLE_VALUE;
    }
    return INVALID_HANDLE_VALUE;
}

int main(int argc, char **argv) {
    int stop_cmd = 0;
    char pipe_name[512] = {0};
    const char *env_sock = getenv("GPUCC_DAEMON_SOCK");
    if (env_sock && env_sock[0]) {
        normalize_pipe_name(env_sock, pipe_name, sizeof(pipe_name));
    } else {
        char user[256] = {0};
        DWORD ulen = (DWORD)sizeof(user);
        if (!GetUserNameA(user, &ulen) || !user[0]) snprintf(user, sizeof(user), "default");
        char raw[300];
        snprintf(raw, sizeof(raw), "gpucc_daemon_%s", user);
        normalize_pipe_name(raw, pipe_name, sizeof(pipe_name));
    }

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--daemon-stop") == 0) stop_cmd = 1;
        else if (strcmp(argv[i], "--daemon-sock") == 0 && i + 1 < argc) {
            normalize_pipe_name(argv[++i], pipe_name, sizeof(pipe_name));
        }
    }

    HANDLE h = connect_pipe(pipe_name);
    if (h == INVALID_HANDLE_VALUE && !stop_cmd) {
        char exe_path[4096];
        DWORD el = GetModuleFileNameA(NULL, exe_path, (DWORD)sizeof(exe_path));
        if (el > 0 && el < sizeof(exe_path)) {
            char *slash = strrchr(exe_path, '\\');
            if (!slash) slash = strrchr(exe_path, '/');
            char daemon_exe[4096];
            if (slash) {
                size_t dir_len = (size_t)(slash - exe_path + 1);
                snprintf(daemon_exe, sizeof(daemon_exe), "%.*sgpucc.exe", (int)dir_len, exe_path);
            } else {
                snprintf(daemon_exe, sizeof(daemon_exe), "gpucc.exe");
            }
            char cmdline[4608];
            snprintf(cmdline, sizeof(cmdline), "\"%s\" --daemon --daemon-sock \"%s\"", daemon_exe, pipe_name);
            STARTUPINFOA si;
            PROCESS_INFORMATION pi;
            ZeroMemory(&si, sizeof(si));
            ZeroMemory(&pi, sizeof(pi));
            si.cb = sizeof(si);
            if (CreateProcessA(daemon_exe, cmdline, NULL, NULL, FALSE,
                               DETACHED_PROCESS | CREATE_NO_WINDOW, NULL, NULL, &si, &pi)) {
                CloseHandle(pi.hThread);
                CloseHandle(pi.hProcess);
                for (int tries = 0; tries < 1500; ++tries) {
                    Sleep(10);
                    h = connect_pipe(pipe_name);
                    if (h != INVALID_HANDLE_VALUE) break;
                }
            }
        }
    }
    if (h == INVALID_HANDLE_VALUE) {
        if (stop_cmd) return 0;
        fprintf(stderr, "gpucc-client: cannot connect to daemon at %s\n", pipe_name);
        return 1;
    }

    uint8_t stack_buf[8192];
    Buf req = { stack_buf, 0, sizeof(stack_buf), 0 };
    if (!buf_u32(&req, DAEMON_MAGIC) || !buf_u32(&req, stop_cmd ? DCMD_STOP : DCMD_COMPILE)) {
        CloseHandle(h);
        return 1;
    }
    if (!stop_cmd) {
        char cwdbuf[4096];
        const char *cwd = _getcwd(cwdbuf, sizeof(cwdbuf)) ? cwdbuf : ".";
        buf_str(&req, cwd, strlen(cwd));
        uint32_t nenv = 0;
        size_t nkeys = sizeof(ENV_KEYS) / sizeof(ENV_KEYS[0]);
        for (size_t i = 0; i < nkeys; ++i) if (getenv(ENV_KEYS[i])) ++nenv;
        buf_u32(&req, nenv);
        for (size_t i = 0; i < nkeys; ++i) {
            const char *v = getenv(ENV_KEYS[i]);
            if (v) {
                buf_str(&req, ENV_KEYS[i], strlen(ENV_KEYS[i]));
                buf_str(&req, v, strlen(v));
            }
        }
        buf_u32(&req, (uint32_t)argc);
        for (int i = 0; i < argc; ++i) buf_str(&req, argv[i], strlen(argv[i]));
    }

    int ok = write_all_handle(h, req.data, req.len);
    if (req.heap) free(req.data);
    if (!ok) { CloseHandle(h); return 1; }
    FlushFileBuffers(h);

    uint32_t rc_u = 1, out_len = 0, err_len = 0;
    if (!read_u32_handle(h, &rc_u) || !read_u32_handle(h, &out_len) || out_len > (64u << 20)) {
        CloseHandle(h);
        return 1;
    }
    if (out_len > 0) {
        char *buf = (char *)malloc(out_len);
        if (!buf || !read_all_handle(h, buf, out_len)) { free(buf); CloseHandle(h); return 1; }
        fwrite(buf, 1, out_len, stdout);
        free(buf);
    }
    if (!read_u32_handle(h, &err_len) || err_len > (64u << 20)) {
        CloseHandle(h);
        return 1;
    }
    if (err_len > 0) {
        char *buf = (char *)malloc(err_len);
        if (!buf || !read_all_handle(h, buf, err_len)) { free(buf); CloseHandle(h); return 1; }
        fwrite(buf, 1, err_len, stderr);
        free(buf);
    }
    CloseHandle(h);
    fflush(stdout);
    fflush(stderr);
    return (int)(int32_t)rc_u;
}
#else
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#define DAEMON_MAGIC 0x47505543u /* "GPUC" */
#define DCMD_COMPILE 1u
#define DCMD_STOP    2u

static const char *const ENV_KEYS[] = {
    "GPUCC_TRACE",
    "GPUCC_NO_PCH",
    "GPUCC_MAX_PCHS",
    "GPUCC_NO_COMP_PCH",
    "GPUCC_KEEP_ASM",
    "GPUCC_NO_INPROC_ASM",
    "GPUCC_NO_TAIL_SCHED",
    "GPUCC_DISK_THREADS",
};

typedef struct {
    uint8_t *data;
    size_t   len;
    size_t   cap;
    int      heap;
} Buf;

static int buf_reserve(Buf *b, size_t extra) {
    if (b->len + extra <= b->cap) return 1;
    size_t ncap = b->cap ? b->cap * 2 : 4096;
    while (ncap < b->len + extra) ncap *= 2;
    uint8_t *p = b->heap ? (uint8_t *)realloc(b->data, ncap) : (uint8_t *)malloc(ncap);
    if (!p) return 0;
    if (!b->heap && b->len > 0) memcpy(p, b->data, b->len);
    b->data = p;
    b->cap = ncap;
    b->heap = 1;
    return 1;
}

static int buf_u32(Buf *b, uint32_t v) {
    if (!buf_reserve(b, 4)) return 0;
    uint8_t *p = b->data + b->len;
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
    b->len += 4;
    return 1;
}

static int buf_str(Buf *b, const char *s, size_t n) {
    if (!buf_u32(b, (uint32_t)n)) return 0;
    if (n > 0) {
        if (!buf_reserve(b, n)) return 0;
        memcpy(b->data + b->len, s, n);
        b->len += n;
    }
    return 1;
}

static int write_all_fd(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t w = write(fd, p + done, n - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (w == 0) return 0;
        done += (size_t)w;
    }
    return 1;
}

static int read_all_fd(int fd, void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t r = read(fd, p + done, n - done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (r == 0) return 0;
        done += (size_t)r;
    }
    return 1;
}

static int read_u32_fd(int fd, uint32_t *out) {
    uint8_t t[4];
    if (!read_all_fd(fd, t, 4)) return 0;
    *out = (uint32_t)t[0] | ((uint32_t)t[1] << 8) |
           ((uint32_t)t[2] << 16) | ((uint32_t)t[3] << 24);
    return 1;
}

static int relay_str_fd(int sock_fd, int dst_fd) {
    uint32_t len = 0;
    if (!read_u32_fd(sock_fd, &len) || len > (64u << 20)) return 0;
    if (len == 0) return 1;
    uint8_t stack_buf[8192];
    uint32_t rem = len;
    while (rem > 0) {
        uint32_t chunk = rem > sizeof(stack_buf) ? (uint32_t)sizeof(stack_buf) : rem;
        if (!read_all_fd(sock_fd, stack_buf, chunk)) return 0;
        if (!write_all_fd(dst_fd, stack_buf, chunk)) return 0;
        rem -= chunk;
    }
    return 1;
}

static int connect_daemon_sock(const char *sock_path) {
    size_t slen = strlen(sock_path);
    struct sockaddr_un addr;
    if (slen >= sizeof(addr.sun_path)) return -1;
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, sock_path, slen + 1);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static int resolve_daemon_exe(char *out, size_t out_sz) {
    const char *env_bin = getenv("GPUCC_DAEMON_BIN");
    if (env_bin && env_bin[0]) {
        size_t n = strlen(env_bin);
        if (n >= out_sz) return 0;
        memcpy(out, env_bin, n + 1);
        return 1;
    }
    char self_path[4096];
    ssize_t el = readlink("/proc/self/exe", self_path, sizeof(self_path) - 1);
    if (el <= 0) return 0;
    self_path[el] = '\0';
    char *slash = strrchr(self_path, '/');
    if (slash) {
        size_t dir_len = (size_t)(slash - self_path + 1);
        if (dir_len + 6 > out_sz) return 0;
        memcpy(out, self_path, dir_len);
        memcpy(out + dir_len, "gpucc", 6);
    } else {
        if (6 > out_sz) return 0;
        memcpy(out, "gpucc", 6);
    }
    return 1;
}

int main(int argc, char **argv) {
    int stop_cmd = 0;
    const char *sock_path = NULL;
    char default_sock[128];

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--daemon-stop") == 0) {
            stop_cmd = 1;
        } else if (strcmp(argv[i], "--daemon-sock") == 0 && i + 1 < argc) {
            sock_path = argv[++i];
        }
    }
    if (!sock_path) {
        const char *env_s = getenv("GPUCC_DAEMON_SOCK");
        if (env_s && env_s[0]) {
            sock_path = env_s;
        } else {
            snprintf(default_sock, sizeof(default_sock), "/tmp/gpucc_daemon_%u.sock", (unsigned)getuid());
            sock_path = default_sock;
        }
    }

    int fd = connect_daemon_sock(sock_path);
    if (fd < 0 && !stop_cmd) {
        char exe_path[4096];
        if (resolve_daemon_exe(exe_path, sizeof(exe_path))) {
            pid_t pid = fork();
            if (pid == 0) {
                setsid();
                int devnull = open("/dev/null", O_RDWR);
                if (devnull >= 0) {
                    dup2(devnull, STDIN_FILENO);
                    dup2(devnull, STDOUT_FILENO);
                    dup2(devnull, STDERR_FILENO);
                    if (devnull > 2) close(devnull);
                }
                unsetenv("GPUCC_DAEMON");
                char *dargv[] = { exe_path, (char *)"--daemon", (char *)"--daemon-sock", (char *)sock_path, NULL };
                execv(exe_path, dargv);
                _exit(127);
            }
            for (int tries = 0; tries < 2000; tries++) {
                usleep(5000);
                fd = connect_daemon_sock(sock_path);
                if (fd >= 0) break;
            }
        }
    }
    if (fd < 0) {
        if (stop_cmd) _exit(0);
        fprintf(stderr, "gpucc-client: cannot connect to daemon at %s\n", sock_path);
        _exit(1);
    }

    uint8_t stack_req[16384];
    Buf req = { stack_req, 0, sizeof(stack_req), 0 };
    if (!buf_u32(&req, DAEMON_MAGIC) || !buf_u32(&req, stop_cmd ? DCMD_STOP : DCMD_COMPILE)) {
        close(fd);
        _exit(1);
    }

    if (!stop_cmd) {
        char cwdbuf[4096];
        const char *cwd = getcwd(cwdbuf, sizeof(cwdbuf)) ? cwdbuf : ".";
        if (!buf_str(&req, cwd, strlen(cwd))) { close(fd); _exit(1); }

        const size_t nkeys = sizeof(ENV_KEYS) / sizeof(ENV_KEYS[0]);
        const char *vals[sizeof(ENV_KEYS) / sizeof(ENV_KEYS[0])];
        uint32_t nenv = 0;
        for (size_t i = 0; i < nkeys; i++) {
            vals[i] = getenv(ENV_KEYS[i]);
            if (vals[i]) nenv++;
        }
        if (!buf_u32(&req, nenv)) { close(fd); _exit(1); }
        for (size_t i = 0; i < nkeys; i++) {
            if (vals[i]) {
                if (!buf_str(&req, ENV_KEYS[i], strlen(ENV_KEYS[i])) ||
                    !buf_str(&req, vals[i], strlen(vals[i]))) {
                    close(fd);
                    _exit(1);
                }
            }
        }

        if (!buf_u32(&req, (uint32_t)argc)) { close(fd); _exit(1); }
        for (int i = 0; i < argc; i++) {
            if (!buf_str(&req, argv[i], strlen(argv[i]))) { close(fd); _exit(1); }
        }
    }

    int ok = write_all_fd(fd, req.data, req.len);
    if (req.heap) free(req.data);
    if (!ok) {
        close(fd);
        _exit(1);
    }

    uint32_t rc_u = 1;
    if (!read_u32_fd(fd, &rc_u) ||
        !relay_str_fd(fd, STDOUT_FILENO) ||
        !relay_str_fd(fd, STDERR_FILENO)) {
        close(fd);
        _exit(1);
    }
    close(fd);
    _exit((int)(int32_t)rc_u);
}

#endif
