# Build from stdin with an empty context. Use Debian's signed package indexes.
FROM debian:bookworm-slim
RUN set -eu; \
    apt-get update; \
    apt-get install -y --no-install-recommends qemu-system-x86 seabios busybox-static python3; \
    busybox --list | grep -qx poweroff; \
    cd /tmp; \
    kernel=$(apt-cache depends linux-image-amd64 | awk '$2 ~ /^linux-image-[0-9].*-amd64$/ {print $2; exit}'); \
    test -n "$kernel"; apt-get download "$kernel"; \
    dpkg-deb -x ./*.deb extracted; \
    cp extracted/boot/vmlinuz-* /kernel; chmod 444 /kernel; \
    cp -L "extracted/usr/share/doc/$kernel/copyright" /kernel.copyright; \
    file_sha256() { sha256sum "$1" | cut -d ' ' -f1; }; \
    printf '%s %s %s %s\n' "$kernel" "$(dpkg-deb -f ./*.deb Version)" "$(file_sha256 /kernel)" "$(file_sha256 /kernel.copyright)" > /versions; \
    for pkg in qemu-system-x86 busybox-static; do \
        binary=/usr/bin/qemu-system-x86_64; if [ "$pkg" = busybox-static ]; then binary=/bin/busybox; fi; \
        printf '%s %s %s %s\n' "$pkg" "$(dpkg-query -W -f='${Version}' "$pkg")" "$(file_sha256 "$binary")" "$(file_sha256 "/usr/share/doc/$pkg/copyright")" >> /versions; \
    done; \
    rm -rf extracted ./*.deb /var/lib/apt/lists/*
USER 65534:65534
