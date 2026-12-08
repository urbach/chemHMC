# chemHMC
 
At this stage is this directory is just a template for a project with kokkos

# Prerequisites

we need 

* [yaml-cpp](https://github.com/jbeder/yaml-cpp)

to install it you can try
```
sudo apt-get install libyaml-cpp-dev
```
or install manually
```
git clone https://github.com/jbeder/yaml-cpp
cd yaml-cpp
mkdir build
cd build
cmake -DCMAKE_INSTALL_PREFIX="../install_dir" ..
make
make install
```

Then in the `do_cmake_$$$.sh` file you need to specify 
```
-DCMAKE_PREFIX_PATH="installation/dir/of/yaml-cpp"
```

# Download 

To fetch the code:
```
git clone git@github.com:urbach/chemHMC.git
cd chemHMC
cd code
git submodule update --init --recursive
```

# Building

Kokkos can be built for different devices

Detailed potential, force and neighbor-list timings are enabled by default.
Configure with `-DCHEMHMC_ENABLE_DETAILED_TIMING=OFF` to remove these timers and
the LJ neighbor-list force fence used for timing. Total run timing remains enabled.

# Optional potential backends

MLIAP, MBX, and DeePMD are disabled by default. You can build the core from `code/`
with the default options.

```bash
cmake -S . -B builds/core
cmake --build builds/core
```

To enable a backend, pass the corresponding option when you configure the build.

- `-DCHEMHMC_ENABLE_MLIAP=ON` requires LibTorch (`Torch_DIR`).
- `-DCHEMHMC_ENABLE_MBX=ON` requires MBX and FFTW (`MBX_HOME` and `FFTW_HOME` can point to their installation prefixes).
- `-DCHEMHMC_ENABLE_DEEPMD=ON` requires DeePMD-kit (`DeePMD_DIR`).

YAML input that requests a disabled backend reports the option to enable it.

## openMP build

you can use the script `do_cmake_openMP.sh`

``` 
cd builds/openMP
bash do_cmake_openMP.sh
make
```

## CUDA build

you can check the directories
```
builds/qbig_ampere
builds/qbig_kepler
builds/qbig_pascal
```
for some builds with CUDA, a list of option can be found in https://kokkos.github.io/kokkos-core-wiki/keywords.html.

Make sure the `default_arch` in `code/external/kokkos/bin/nvcc_wrapper` matches the lowest supported version shown in `nvcc --list-gpu-arch`.
By default `sm_35` is set there which is suitable for the above specified Kepler architecture.


# Infile 

the infile is written in the yaml format, an example is in 
```
/build/test.yaml
```

# Test and tutorial

The executable 
```
build/main/main
```
will be generated in the compilation, assuming you are in the directory `build/main/`, it can be executed as
```
./main -i ../test.yaml
```
