#ifndef LJ_HPP
#define LJ_HPP

#include "Calc.hpp"
#include "global.hpp"
#include <Kokkos_Core.hpp>
#include <functional>
#include <vector>
#include <atom.hpp>
#include <iostream>
#include <iomanip>
#include "yaml-cpp/yaml.h"
#include "particles.hpp"
#include "Input_reader.hpp"
class LJ : public Calc {
public:
    LJ() = default;
    ~LJ() override = default;

    void init(const particles_instance& particles) override;
    double potential(const particles_instance& particles) override;
    void force(const particles_instance& particles, type_f& f) override;

    struct Tag_potential_AMIC_inner_parallel {};
    struct Tag_force_AMIC_inner_parallel {};

private:
    typedef Kokkos::TeamPolicy<>::member_type  member_type;
    Kokkos::View<double**> epsilon_mat; ///< matrix containing the LJ_epsilon parameters
    Kokkos::View<double**> sigma_mat; ///< matrix containing the LJ_sigma parameters
    Kokkos::View<double**>::HostMirror h_epsilon_mat; ///< host mirror of epsilon_mat
    Kokkos::View<double**>::HostMirror h_sigma_mat; ///< host mirror of sigma_mat

    double L[dim_space];
    double inverse_L[dim_space];
    double inverse_halved_L[dim_space];
    double cutoff_squared;
};

class LJ_verlet : public Calc {
public:
    LJ_verlet(YAML::Node doc);
    ~LJ_verlet() override = default;

    void init(const particles_instance& particles) override;
    double potential(const particles_instance& particles) override;
    void force(const particles_instance& particles, type_f& f) override;

    struct Tag_potential_verlet {};
    struct Tag_force_verlet {};

private:
    typedef Kokkos::TeamPolicy<>::member_type  member_type;
    Kokkos::View<double**> epsilon_mat; ///< matrix containing the LJ_epsilon parameters
    Kokkos::View<double**> sigma_mat; ///< matrix containing the LJ_sigma parameters
    Kokkos::View<double**>::HostMirror h_epsilon_mat; ///< host mirror of epsilon_mat
    Kokkos::View<double**>::HostMirror h_sigma_mat; ///< host mirror of sigma_mat

    /// If shifted potential is requested
    bool shift_potential = false;
    Kokkos::View<double**> shift_mat; ///< matrix containing the shift values for the potential
    Kokkos::View<double**>::HostMirror h_shift_mat; ///< host mirror of shift_mat

    void compute_potential_shifts(double cutoff_squared);

    double L[dim_space];
    double inverse_L[dim_space];
    double inverse_halved_L[dim_space];
    double cutoff_squared;
};

class LJ_smoothed : public Calc {
public:
    LJ_smoothed(YAML::Node doc);
    ~LJ_smoothed() override = default;

    void init(const particles_instance& particles) override;
    double potential(const particles_instance& particles) override;
    void force(const particles_instance& particles, type_f& f) override;

    struct Tag_potential_smoothed {};
    struct Tag_force_smoothed {};

private:
    typedef Kokkos::TeamPolicy<>::member_type  member_type;
    Kokkos::View<double**> epsilon_mat; ///< matrix containing the LJ_epsilon parameters
    Kokkos::View<double**> sigma_mat; ///< matrix containing the LJ_sigma parameters
    Kokkos::View<double**>::HostMirror h_epsilon_mat; ///< host mirror of epsilon_mat
    Kokkos::View<double**>::HostMirror h_sigma_mat; ///< host mirror of sigma_mat

    // smoothing constants from the SI of 10.1103/PhysRevLett.134.128201
    Kokkos::View<double**> C_0_mat;
    Kokkos::View<double**> C_1_mat;
    Kokkos::View<double**> C_2_mat;
    Kokkos::View<double**> C_3_mat;
    Kokkos::View<double**> C_4_mat;
    Kokkos::View<double**> U_0_mat;

    Kokkos::View<double**>::HostMirror h_C_0_mat;
    Kokkos::View<double**>::HostMirror h_C_1_mat;
    Kokkos::View<double**>::HostMirror h_C_2_mat;
    Kokkos::View<double**>::HostMirror h_C_3_mat;
    Kokkos::View<double**>::HostMirror h_C_4_mat;
    Kokkos::View<double**>::HostMirror h_U_0_mat;

    void compute_smoothing_constants();

    double L[dim_space];
    double inverse_L[dim_space];
    double inverse_halved_L[dim_space];
    double cutoff_squared;
    double inner_cutoff;
    double inner_cutoff_squared;
};
#endif
