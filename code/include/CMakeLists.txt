
set(chemHMC_header
    HMC.hpp
    ../modules/integrators/integrator_type.hpp
    ../modules/integrators/leapfrog.hpp
    ../modules/integrators/OMF2.hpp
    ../modules/integrators/OMF4.hpp
    ../modules/integrators/velocity_verlet.hpp
    ../modules/integrators/integrator.hpp
    ../modules/integrators/SHAKE.hpp
    Input_reader.hpp
    Parameters.hpp
    particles.hpp
    atom.hpp
    ../modules/potentials/molecules/bonds.hpp
    ../modules/potentials/non_bonded_interactions/coulomb_ewald.hpp
    ../modules/potentials/non_bonded_interactions/coulomb_pppm.hpp
    ../modules/potentials/non_bonded_interactions/coulomb_direct.hpp
    ../modules/potentials/non_bonded_interactions/LJ.hpp
    Calc.hpp
    Calc_Manager.hpp
    CV_Manager.hpp
    Umbrella_Sampling.hpp
    ../modules/neighbor_list/Neighbor_list.hpp
)

set(chemHMC_scr 
    ../modules/HMC.cpp
    ../modules/potentials/non_bonded_interactions/LJ.cpp
    ../modules/potentials/non_bonded_interactions/coulomb_ewald.cpp
    ../modules/potentials/non_bonded_interactions/coulomb_pppm.cpp
    ../modules/potentials/non_bonded_interactions/coulomb_direct.cpp
    ../modules/Calc_Manager.cpp
    ../modules/CV_Manager.cpp
    ../modules/Umbrella_Sampling.cpp
    ../modules/Input_reader.cpp
    ../modules/integrators/integrator_type.cpp
    ../modules/integrators/leapfrog.cpp
    ../modules/integrators/OMF2.cpp
    ../modules/integrators/OMF4.cpp
    ../modules/integrators/velocity_verlet.cpp
    ../modules/integrators/SHAKE.cpp
    ../modules/particles/particles.cpp
    ../modules/neighbor_list/Neighbor_list.cpp
    ../modules/potentials/molecules/bonds.cpp
    ../modules/neighbor_list/Neighbor_list_bonds.cpp
    ../modules/neighbor_list/Neighbor_list_cell.cpp
)
add_library(chemHMC STATIC ${chemHMC_header} ${chemHMC_scr})
target_link_libraries(chemHMC PUBLIC ${YAML_CPP_LIBRARIES} Kokkos::kokkos)
set_target_properties(chemHMC PROPERTIES LINKER_LANGUAGE CXX)

if(CHEMHMC_ENABLE_DETAILED_TIMING)
    target_compile_definitions(chemHMC PUBLIC CHEMHMC_ENABLE_DETAILED_TIMING)
endif()

if(CHEMHMC_ENABLE_MLIAP)
    target_sources(chemHMC PRIVATE
        ../modules/potentials/MLIAP/mliap.cpp
        ../modules/potentials/MLIAP/mliap.hpp
    )
    target_link_libraries(chemHMC PRIVATE ${TORCH_LIBRARIES})
    target_compile_definitions(chemHMC PRIVATE CHEMHMC_HAS_MLIAP)
    if(TORCH_CXX_FLAGS)
        # Keep the C++ ABI consistent between the library and its callers.
        separate_arguments(torch_compile_options NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
        target_compile_options(chemHMC PUBLIC ${torch_compile_options})
    endif()
endif()

if(CHEMHMC_ENABLE_MBX)
    target_sources(chemHMC PRIVATE
        ../modules/potentials/MBX/MBX.cpp
        ../modules/potentials/MBX/MBX.hpp
    )
    target_include_directories(chemHMC PRIVATE "${CHEMHMC_MBX_INCLUDE_DIR}")
    target_link_libraries(chemHMC PRIVATE "${CHEMHMC_MBX_LIBRARY}" "${CHEMHMC_FFTW_LIBRARY}")
    target_compile_definitions(chemHMC PRIVATE CHEMHMC_HAS_MBX)
endif()

if(CHEMHMC_ENABLE_DEEPMD)
    find_package(DeePMD REQUIRED)
    target_sources(chemHMC PRIVATE
        ../modules/potentials/DeePMD/DeePMD.cpp
        ../modules/potentials/DeePMD/DeePMD.hpp
    )
    target_link_libraries(chemHMC PRIVATE DeePMD::deepmd_c)
    target_compile_definitions(chemHMC PRIVATE CHEMHMC_HAS_DEEPMD)
endif()

# Static MBX needs OpenMP after the MBX archive on the link line.
target_link_libraries(chemHMC PUBLIC OpenMP::OpenMP_CXX)
