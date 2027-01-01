ARCH=`uname -m`

custom_init_packages() {
    # Set packages based on determined family
    case "$PKG_FAMILY" in
        debian)
            if [ "$ARCH" = "aarch64" ]; then
                PACKAGES+=("libsimde-dev")
            fi
            ;;
        redhat)
            if [ "$ARCH" = "aarch64" ]; then
                PACKAGES+=("simde-devel")
            fi
            ;;
    esac
}

custom_init_options() {
    # current mpi_ulfm only exist for amd64 so aarch64 should skip
    if [ "$ARCH" = "aarch64" ]; then
        distributed = 0
    fi
}
