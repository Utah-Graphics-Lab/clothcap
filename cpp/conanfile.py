from conan import ConanFile
from conan.tools.cmake import CMakeDeps, CMakeToolchain


class ClothCapTriangulate(ConanFile):
    settings = "os", "compiler", "build_type", "arch"

    options = {
        # Where Ceres comes from:
        #   "conan":    pull ceres-solver from Conan Center. Convenient, but the
        #               recipe has no CUDA support, so USE_CUDA_SPARSE is out.
        #   "external": use a Ceres you built yourself (vcpkg, or from source
        #               with -DUSE_CUDA=ON). Ceres is left out of the Conan graph
        #               and CMake finds it via `ceres_dir` below / CMAKE_PREFIX_PATH.
        "ceres_from": ["conan", "external"],
        # Install prefix of an external Ceres (and its deps), e.g. a vcpkg tree:
        #   "D:/code/vcpkg/installed/x64-windows".
        # Prepended to CMAKE_PREFIX_PATH so find_package(Ceres) and Ceres' own
        # find_dependency(glog/SuiteSparse/...) all resolve from it. Only used
        # when ceres_from=external; empty means rely on CMAKE_PREFIX_PATH.
        "ceres_prefix": ["ANY"],
    }
    default_options = {
        "ceres_from": "conan",
        "ceres_prefix": "",
    }

    def requirements(self):
        self.requires("spdlog/1.15.3")
        self.requires("eigen/3.4.0")
        self.requires("opencv/4.11.0")
        self.requires("onetbb/2021.12.0")
        if self.options.ceres_from == "conan":
            self.requires("ceres-solver/2.2.0")

    def configure(self):
        self.options["spdlog"].shared = False

        # onetbb's tbbbind requires a shared hwloc. onetbb is always present:
        # triangulation.cpp includes <tbb/tbb.h> regardless of where Ceres
        # comes from. TBB is shared on Windows (static is unsupported and still
        # needs a shared hwloc), so its runtime DLLs are deployed next to the
        # built extension by CMakeLists.
        self.options["hwloc"].shared = True

        if self.options.ceres_from == "conan":
            # Build Conan's Ceres with TBB-based parallelism, resolved by
            # CMakeLists' find_package(TBB) to the same onetbb package.
            self.options["ceres-solver"].use_TBB = True
            # Use real glog instead of Ceres' bundled miniglog. miniglog compiles
            # in all VLOG output unconditionally (spamming stderr regardless of
            # the solver's SILENT logging_type) and the recipe notes a perf
            # drawback; glog gates VLOG on the runtime FLAGS_v (0 = silent).
            self.options["ceres-solver"].use_glog = True

        # We only use OpenCV's core + calib3d (which needs imgproc, features2d,
        # flann). Disable every other module and external dependency so Conan
        # builds a minimal OpenCV instead of the full kitchen sink.
        cv = self.options["opencv"]
        # Modules: keep calib3d + its deps, drop the rest.
        cv.calib3d = True
        cv.features2d = True
        cv.flann = True
        cv.imgproc = True
        cv.dnn = False
        cv.gapi = False
        cv.highgui = False
        cv.imgcodecs = False
        cv.ml = False
        cv.objdetect = False
        cv.photo = False
        cv.stitching = False
        cv.video = False
        cv.videoio = False
        cv.world = False
        # External deps pulled in by the dropped modules.
        cv.with_protobuf = False
        cv.with_flatbuffers = False
        cv.with_ffmpeg = False
        cv.with_msmf = False
        cv.with_msmf_dxva = False
        cv.with_quirc = False
        cv.with_gtk = False
        cv.with_qt = False
        # Image codecs (imgcodecs is off, so none are needed).
        cv.with_jpeg = False
        cv.with_png = False
        cv.with_tiff = False
        cv.with_webp = False
        cv.with_openexr = False
        cv.with_jpeg2000 = False
        cv.with_avif = False
        cv.with_imgcodec_hdr = False
        cv.with_imgcodec_pfm = False
        cv.with_imgcodec_pxm = False
        cv.with_imgcodec_sunraster = False

    def generate(self):
        deps = CMakeDeps(self)
        deps.generate()

        tc = CMakeToolchain(self)
        # Hand CMake the prefix of an external (self-built) Ceres. CMakeLists
        # prepends it to CMAKE_PREFIX_PATH (augmenting, not replacing, Conan's)
        # so find_package(Ceres) and its transitive find_dependency() calls all
        # resolve from there instead of a Conan-generated config.
        if self.options.ceres_from == "external" and self.options.ceres_prefix:
            tc.variables["EXTERNAL_CERES_PREFIX"] = str(self.options.ceres_prefix)
        tc.generate()
