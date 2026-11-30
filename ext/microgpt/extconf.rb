require 'mkmf'

$CFLAGS << ' -O3 -ffast-math'

# Matrix multiplication is most of the work, so link a BLAS when one is
# installed: Apple Accelerate on macOS, otherwise the first of OpenBLAS, BLIS
# or ATLAS that provides cblas.h and cblas_dgemm. Without one, native.c uses
# plain C loops. Set MICROGPT_NO_BLAS=1 to build without it anyway.
#
#   Debian/Ubuntu: apt install libopenblas-dev
#   Fedora:        dnf install openblas-devel
#   macOS:         nothing to install
def find_cblas
  return nil if ENV['MICROGPT_NO_BLAS']

  if RUBY_PLATFORM =~ /darwin/
    $defs << '-DHAVE_ACCELERATE' << '-DACCELERATE_NEW_LAPACK'
    $LDFLAGS << ' -framework Accelerate'
    return 'Accelerate'
  end

  { 'openblas' => 'OpenBLAS', 'blis' => 'BLIS', 'cblas' => 'ATLAS' }.each do |lib, name|
    # pkg-config knows where distributions put the headers (e.g. Fedora's
    # /usr/include/openblas); fall back to the default search paths.
    from_pkg_config = pkg_config(lib)
    next unless find_header('cblas.h', '/usr/include/openblas', '/usr/local/opt/openblas/include',
                            '/opt/homebrew/opt/openblas/include')
    # pkg-config already added the library to the link flags
    found = from_pkg_config ? have_func('cblas_dgemm', 'cblas.h') : have_library(lib, 'cblas_dgemm', 'cblas.h')
    return name if found
  end
  nil
end

blas = find_cblas
if blas
  $defs << '-DUSE_CBLAS' << %(-DMICROGPT_BLAS='"#{blas}"')
  message "matmul will use #{blas}\n"
else
  message "no BLAS found: matmul will use plain C loops (see ext/microgpt/extconf.rb)\n"
end

# Settings go in extconf.h rather than compiler flags: mkmf rewrites it only
# when they change, and objects depend on it, so switching BLAS on or off
# rebuilds native.o instead of silently keeping the old one.
create_header
create_makefile('native')
