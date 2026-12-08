#include "LJ.hpp"
#include "Calc.hpp"
#include "global.hpp"
#include <Kokkos_Core.hpp>
#include <functional>
#include <vector>
#include <atom.hpp>
#include <iostream>
#include <iomanip>
#include "particles.hpp"
#include <cmath> // For potential calculations
#include <stdexcept>

//////////////////////////////
//   CUTOFF TREATMENT       //
//////////////////////////////

void LJ_cutoff::parse(YAML::Node lj) {
    if (lj["cutoff_scheme"]) {
        const std::string s = lj["cutoff_scheme"].as<std::string>();
        if (s == "none") scheme = LJ_CUT_NONE;
        else if (s == "shift") scheme = LJ_CUT_SHIFT;
        else if (s == "force_shift") scheme = LJ_CUT_FORCE_SHIFT;
        else if (s == "switch") scheme = LJ_CUT_SWITCH;
        else throw std::runtime_error("Error: LJ: unknown cutoff_scheme '" + s + "' (use none, shift, force_shift or switch)");
        if (lj["shift_potential"]) {
            printf("Warning: LJ: both cutoff_scheme and shift_potential are given, shift_potential is ignored\n");
        }
    } else if (lj["shift_potential"]) {
        // Legacy key. An empty value ("shift_potential:") means true, as in the existing input files.
        const YAML::Node sp = lj["shift_potential"];
        scheme = (sp.IsNull() || sp.as<bool>()) ? LJ_CUT_SHIFT : LJ_CUT_NONE;
    }
    if (scheme == LJ_CUT_SWITCH) {
        if (!lj["switch_on"]) throw std::runtime_error("Error: LJ: cutoff_scheme 'switch' requires switch_on (distance where the switch starts)");
        r_on = lj["switch_on"].as<double>();
    }
}

void LJ_cutoff::init(const Kokkos::View<double**>::HostMirror& h_epsilon_mat,
                     const Kokkos::View<double**>::HostMirror& h_sigma_mat, double cutoff_squared) {
    r_c = std::sqrt(cutoff_squared);
    if (scheme == LJ_CUT_SWITCH && !(r_on > 0.0 && r_on < r_c)) {
        throw std::runtime_error("Error: LJ: switch_on must satisfy 0 < switch_on < cutoff");
    }
    v_shift = Kokkos::View<double**>("LJ_v_shift", h_sigma_mat.extent(0), h_sigma_mat.extent(1));
    dv_shift = Kokkos::View<double**>("LJ_dv_shift", h_sigma_mat.extent(0), h_sigma_mat.extent(1));
    auto h_v_shift = Kokkos::create_mirror_view(v_shift);
    auto h_dv_shift = Kokkos::create_mirror_view(dv_shift);
    for (size_t i = 0; i < h_sigma_mat.extent(0); ++i) {
        for (size_t j = 0; j < h_sigma_mat.extent(1); ++j) {
            const double sigma = h_sigma_mat(i, j);
            const double epsilon = h_epsilon_mat(i, j);
            const double sr2 = sigma * sigma / cutoff_squared;
            const double sr6 = sr2 * sr2 * sr2;
            h_v_shift(i, j) = epsilon * sr6 * (sr6 - 1.0);                   // V(r_c)/4
            h_dv_shift(i, j) = -24.0 * epsilon / r_c * sr6 * (2.0 * sr6 - 1.0); // dV/dr(r_c)
        }
    }
    Kokkos::deep_copy(v_shift, h_v_shift);
    Kokkos::deep_copy(dv_shift, h_dv_shift);
    printf("LJ: cutoff = %g A, cutoff_scheme = %s\n", r_c, name().c_str());
}

std::string LJ_cutoff::name() const {
    switch (scheme) {
        case LJ_CUT_NONE: return "none (plain truncation: energy and force jump at r_c)";
        case LJ_CUT_SHIFT: return "shift (energy shifted: force jumps at r_c)";
        case LJ_CUT_FORCE_SHIFT: return "force_shift (energy and force continuous at r_c)";
        case LJ_CUT_SWITCH: return "switch (C^4 switch from " + std::to_string(r_on) + " A to r_c)";
    }
    return "unknown";
}

//////////////////////////////
//   ALL PAIRS (CUTOFF)     //
//////////////////////////////

LJ::LJ(YAML::Node doc) {
    cutoff.parse(doc["LJ"]);
}

void LJ::init(const particles_instance& particles) {
    std::cout << particles.N << std::endl;
    const int ntypes = particles.h_epsilon_mat.extent(0);
    potential_coeff12 = Kokkos::View<double**>("LJ_potential_coeff12", ntypes, ntypes);
    potential_coeff6 = Kokkos::View<double**>("LJ_potential_coeff6", ntypes, ntypes);
    force_coeff12 = Kokkos::View<double**>("LJ_force_coeff12", ntypes, ntypes);
    force_coeff6 = Kokkos::View<double**>("LJ_force_coeff6", ntypes, ntypes);
    auto h_potential_coeff12 = Kokkos::create_mirror_view(potential_coeff12);
    auto h_potential_coeff6 = Kokkos::create_mirror_view(potential_coeff6);
    auto h_force_coeff12 = Kokkos::create_mirror_view(force_coeff12);
    auto h_force_coeff6 = Kokkos::create_mirror_view(force_coeff6);
    for (int i = 0; i < ntypes; ++i) {
        for (int j = 0; j < ntypes; ++j) {
            double sigma = particles.h_sigma_mat(i, j);
            double sigma2 = sigma * sigma;
            double sigma6 = sigma2 * sigma2 * sigma2;
            h_potential_coeff6(i, j) = 4.0 * particles.h_epsilon_mat(i, j) * sigma6;
            h_potential_coeff12(i, j) = h_potential_coeff6(i, j) * sigma6;
            h_force_coeff6(i, j) = 6.0 * h_potential_coeff6(i, j);
            h_force_coeff12(i, j) = 12.0 * h_potential_coeff12(i, j);
        }
    }
    Kokkos::deep_copy(potential_coeff12, h_potential_coeff12);
    Kokkos::deep_copy(potential_coeff6, h_potential_coeff6);
    Kokkos::deep_copy(force_coeff12, h_force_coeff12);
    Kokkos::deep_copy(force_coeff6, h_force_coeff6);
    cutoff_squared = particles.cutoff_squared;
    cutoff.init(h_epsilon_mat, h_sigma_mat, cutoff_squared);
}

double LJ::potential(const particles_instance& particles) {
    double result;
    // Capture all needed members of particle here. We do not want to reference 
    // any members of particles directly inside of the kernel, as the class contains
    // functions that are not device safe. This would trigger a lot of compiler warnings.
    auto& x = particles.x;
    auto& id = particles.id;
    auto& L = particles.L;
    auto& inverse_halved_L = particles.inverse_halved_L;
    auto& cutoff_squared = this->cutoff_squared;
    auto& potential_coeff12 = this->potential_coeff12;
    auto& potential_coeff6 = this->potential_coeff6;
    auto& sigma_mat = this->sigma_mat;
    auto& epsilon_mat = this->epsilon_mat;
    const int scheme = cutoff.scheme;
    const double r_c = cutoff.r_c, r_on = cutoff.r_on;
    auto v_shift = cutoff.v_shift;
    auto dv_shift = cutoff.dv_shift;

    // Outer parallel_reduce
    Kokkos::parallel_reduce(
        "particles-LJ-potential-AMICAIP",
        Kokkos::TeamPolicy<Tag_potential_AMIC_inner_parallel>(x.extent(0), Kokkos::AUTO),
        KOKKOS_LAMBDA(const Tag_potential_AMIC_inner_parallel, const member_type& teamMember, double& V) {
            const int i = teamMember.league_rank();
            double tmpV = 0.0;
            const int type_i = id(i);

            // Perform inner reduction outside nested lambda
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(teamMember, i + 1, x.extent(0)),
                [&](const int j, double& innerV) {
                    if (i != j) {
                        const int type_j = id(j);

                        double rij = x(i, 0) - x(j, 0);
                        rij -= int(rij * inverse_halved_L[0]) * L[0];
                        double r2 = rij * rij;
                        if (r2 > cutoff_squared) return;

                        rij = x(i, 1) - x(j, 1);
                        rij -= int(rij * inverse_halved_L[1]) * L[1];
                        r2 += rij * rij;
                        if (r2 > cutoff_squared) return;

                        rij = x(i, 2) - x(j, 2);
                        rij -= int(rij * inverse_halved_L[2]) * L[2];
                        r2 += rij * rij;

                        if (r2 < cutoff_squared) {
                            double r2inv = 1.0 / r2;
                            double r6inv = r2inv * r2inv * r2inv;
                            innerV += r6inv * (potential_coeff12(type_i, type_j) * r6inv - potential_coeff6(type_i, type_j));
                        }
                    }
                },
                tmpV);

            // Team leader updates the global potential V
            Kokkos::single(Kokkos::PerTeam(teamMember), [&]() {
                V += tmpV;
            });
        },
    result);

    return result;
}

void LJ::force(const particles_instance& particles, type_f& f) {
    // Capture all needed members of particle here. We do not want to reference 
    // any members of particle directly inside of the kernel, as the class contains
    // functions that are not device safe. This would trigger a lot of compiler warnings.
    auto& x = particles.x;
    auto& id = particles.id;
    auto& L = particles.L;
    auto& inverse_halved_L = particles.inverse_halved_L;
    auto& cutoff_squared = this->cutoff_squared;
    auto& force_coeff12 = this->force_coeff12;
    auto& force_coeff6 = this->force_coeff6;
    auto& sigma_mat = this->sigma_mat;
    auto& epsilon_mat = this->epsilon_mat;
    const int scheme = cutoff.scheme;
    const double r_c = cutoff.r_c, r_on = cutoff.r_on;
    auto dv_shift = cutoff.dv_shift;

    typedef Kokkos::TeamPolicy<Tag_force_AMIC_inner_parallel> team_policy;
    // Launch the parallel kernel
    Kokkos::parallel_for("particles-LJ-force-AMICAIP", team_policy(particles.N, Kokkos::AUTO),
                         KOKKOS_LAMBDA(const Tag_force_AMIC_inner_parallel, const member_type& teamMember) {
        const int i = teamMember.league_rank();
        const int type_i = id(i);

        Kokkos::parallel_for(Kokkos::TeamThreadRange(teamMember, i + 1, x.extent(0)),
            [=](const int j) {
                if (i != j) {
                    const int type_j = id(j);

                    // Calculate minimum image distance
                    double rx = x(i, 0) - x(j, 0);
                    rx -= int(rx * inverse_halved_L[0]) * L[0];
                    double r2 = rx * rx;
                    if (r2 > cutoff_squared) return;

                    double ry = x(i, 1) - x(j, 1);
                    ry -= int(ry * inverse_halved_L[1]) * L[1];
                    r2 += ry * ry;
                    if (r2 > cutoff_squared) return;

                    double rz = x(i, 2) - x(j, 2);
                    rz -= int(rz * inverse_halved_L[2]) * L[2];
                    r2 += rz * rz;

                    if (r2 < cutoff_squared) {
                        const double force = lj_pair_dvdr_over_r(scheme, epsilon_mat(type_i, type_j), sigma_mat(type_i, type_j),
                                                                 r2, r_c, r_on, dv_shift(type_i, type_j));
                        // Add forces for particle i
                        Kokkos::atomic_add(&f(i, 0), force * rx);
                        Kokkos::atomic_add(&f(i, 1), force * ry);
                        Kokkos::atomic_add(&f(i, 2), force * rz);
                        // Add  inverse force to particle j
                        Kokkos::atomic_add(&f(j, 0), -force * rx);
                        Kokkos::atomic_add(&f(j, 1), -force * ry);
                        Kokkos::atomic_add(&f(j, 2), -force * rz);
                    }
                }
            });
    });
    Kokkos::fence();
}

//////////////////////////////
//       VERLET LIST        //
//////////////////////////////

LJ_verlet::LJ_verlet(YAML::Node doc) {
    cutoff.parse(doc["LJ"]);
}

void LJ_verlet::init(const particles_instance& particles) {
    std::cout << particles.N << std::endl;
    const int ntypes = particles.h_epsilon_mat.extent(0);
    potential_coeff12 = Kokkos::View<double**>("LJ_potential_coeff12", ntypes, ntypes);
    potential_coeff6 = Kokkos::View<double**>("LJ_potential_coeff6", ntypes, ntypes);
    force_coeff12 = Kokkos::View<double**>("LJ_force_coeff12", ntypes, ntypes);
    force_coeff6 = Kokkos::View<double**>("LJ_force_coeff6", ntypes, ntypes);
    auto h_potential_coeff12 = Kokkos::create_mirror_view(potential_coeff12);
    auto h_potential_coeff6 = Kokkos::create_mirror_view(potential_coeff6);
    auto h_force_coeff12 = Kokkos::create_mirror_view(force_coeff12);
    auto h_force_coeff6 = Kokkos::create_mirror_view(force_coeff6);
    for (int i = 0; i < ntypes; ++i) {
        for (int j = 0; j < ntypes; ++j) {
            double sigma = particles.h_sigma_mat(i, j);
            double sigma2 = sigma * sigma;
            double sigma6 = sigma2 * sigma2 * sigma2;
            h_potential_coeff6(i, j) = 4.0 * particles.h_epsilon_mat(i, j) * sigma6;
            h_potential_coeff12(i, j) = h_potential_coeff6(i, j) * sigma6;
            h_force_coeff6(i, j) = 6.0 * h_potential_coeff6(i, j);
            h_force_coeff12(i, j) = 12.0 * h_potential_coeff12(i, j);
        }
    }
    Kokkos::deep_copy(potential_coeff12, h_potential_coeff12);
    Kokkos::deep_copy(potential_coeff6, h_potential_coeff6);
    Kokkos::deep_copy(force_coeff12, h_force_coeff12);
    Kokkos::deep_copy(force_coeff6, h_force_coeff6);
    cutoff_squared = particles.cutoff_squared;
    cutoff.init(h_epsilon_mat, h_sigma_mat, cutoff_squared);
}

double LJ_verlet::potential(const particles_instance& particles) {
#ifdef CHEMHMC_ENABLE_DETAILED_TIMING
    Kokkos::Timer LJ_timer;
#endif
    double result = 0.0;

    // Capture all needed members of particle here to avoid referencing
    // class members that may not be device-safe.
    auto& x = particles.x;
    auto& id = particles.id;
    auto& verlet_list = particles.neighbor_list->verlet_list;
    auto& neighbour_count = particles.neighbor_list->neighbour_count;
    auto& L = particles.L;
    auto& inverse_halved_L = particles.inverse_halved_L;
    auto& cutoff_squared = this->cutoff_squared;
    auto& potential_coeff12 = this->potential_coeff12;
    auto& potential_coeff6 = this->potential_coeff6;
    auto& sigma_mat = this->sigma_mat;
    auto& epsilon_mat = this->epsilon_mat;
    const int scheme = cutoff.scheme;
    const double r_c = cutoff.r_c, r_on = cutoff.r_on;
    auto v_shift = cutoff.v_shift;
    auto dv_shift = cutoff.dv_shift;

    // Outer parallel_reduce
    Kokkos::parallel_reduce(
        "particles-LJ-potential-verlet-list",
        Kokkos::TeamPolicy<Tag_potential_verlet>(x.extent(0), Kokkos::AUTO),
        KOKKOS_LAMBDA(const Tag_potential_verlet, const member_type& teamMember, double& V) {
            const int i = teamMember.league_rank();
            const int type_i = id(i);
            double tmpV = 0.0;

            if (neighbour_count(i) == 0) return;

            // Inner reduction over neighbors
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(teamMember, neighbour_count(i)),
                [&](const int j, double& innerV) {
                    const int particle_j = verlet_list(i, j);
                    const int type_j = id(particle_j);

                    double rx = x(i, 0) - x(particle_j, 0);
                    rx -= int(rx * inverse_halved_L[0]) * L[0];
                    double r2 = rx * rx;

                    double ry = x(i, 1) - x(particle_j, 1);
                    ry -= int(ry * inverse_halved_L[1]) * L[1];
                    r2 += ry * ry;

                    double rz = x(i, 2) - x(particle_j, 2);
                    rz -= int(rz * inverse_halved_L[2]) * L[2];
                    r2 += rz * rz;

                    if (r2 < cutoff_squared) {
                        innerV += lj_pair_energy_quarter(scheme, epsilon_mat(type_i, type_j), sigma_mat(type_i, type_j),
                                                         r2, r_c, r_on, v_shift(type_i, type_j), dv_shift(type_i, type_j));
                    }
                },
                tmpV);

            // Team leader updates the global potential V
            Kokkos::single(Kokkos::PerTeam(teamMember), [&]() {
                V += tmpV;
            });
        },
    result);
#ifdef CHEMHMC_ENABLE_DETAILED_TIMING
    time_potential += LJ_timer.seconds();
#endif
    return result;
}

void LJ_verlet::force(const particles_instance& particles, type_f& f) {
#ifdef CHEMHMC_ENABLE_DETAILED_TIMING
    Kokkos::Timer LJ_timer;
#endif
    // Capture all needed members of "particles" here. We do not want to reference 
    // any members of "particle" directly inside of the kernel, as the class contains
    // functions that are not device safe. This would trigger a lot of compiler warnings.
    auto& x = particles.x;
    auto& id = particles.id;
    auto& verlet_list = particles.neighbor_list->verlet_list;
    auto& neighbour_count = particles.neighbor_list->neighbour_count;
    auto& L = particles.L;
    auto& inverse_halved_L = particles.inverse_halved_L;
    auto& cutoff_squared = this->cutoff_squared;
    auto& force_coeff12 = this->force_coeff12;
    auto& force_coeff6 = this->force_coeff6;
    auto& sigma_mat = this->sigma_mat;
    auto& epsilon_mat = this->epsilon_mat;
    const int scheme = cutoff.scheme;
    const double r_c = cutoff.r_c, r_on = cutoff.r_on;
    auto dv_shift = cutoff.dv_shift;

    // Outer parallel_for
    typedef Kokkos::TeamPolicy<Tag_force_verlet> team_policy;
    Kokkos::parallel_for(
        "compute_force_verlet_list",
        team_policy(x.extent(0), Kokkos::AUTO),
        KOKKOS_LAMBDA(const Tag_force_verlet, const member_type& teamMember) {
            const int i = teamMember.league_rank();  // Index of the current cell
            const int type_i = id(i);

            if (neighbour_count(i) == 0) return;

            // Loop over all neighbors
            Kokkos::parallel_for(
                Kokkos::TeamThreadRange(teamMember, neighbour_count(i)),
                [&](const int j) {
                    const int particle_j = verlet_list(i, j);
                    const int type_j = id(particle_j);

                    double rx = x(i, 0) - x(particle_j, 0);
                    rx -= int(rx * inverse_halved_L[0]) * L[0];
                    double r2 = rx * rx;

                    double ry = x(i, 1) - x(particle_j, 1);
                    ry -= int(ry * inverse_halved_L[1]) * L[1];
                    r2 += ry * ry;

                    double rz = x(i, 2) - x(particle_j, 2);
                    rz -= int(rz * inverse_halved_L[2]) * L[2];
                    r2 += rz * rz;

                    if (r2 < cutoff_squared) {
                        const double force = lj_pair_dvdr_over_r(scheme, epsilon_mat(type_i, type_j), sigma_mat(type_i, type_j),
                                                                 r2, r_c, r_on, dv_shift(type_i, type_j));

                        // Use atomic add to update forces
                        Kokkos::atomic_add(&f(i, 0), force * rx);
                        Kokkos::atomic_add(&f(i, 1), force * ry);
                        Kokkos::atomic_add(&f(i, 2), force * rz);

                        Kokkos::atomic_add(&f(particle_j, 0), -force * rx);
                        Kokkos::atomic_add(&f(particle_j, 1), -force * ry);
                        Kokkos::atomic_add(&f(particle_j, 2), -force * rz);
                    }
                });
        });
    Kokkos::fence();
    time_force += LJ_timer.seconds();
}

//////////////////////////////
//    Smoothed potential    //
//////////////////////////////

LJ_smoothed::LJ_smoothed(YAML::Node doc) {
    inner_cutoff = check_and_assign_value<double>(doc["LJ"]["smoothed"], "inner_cutoff");
    inner_cutoff_squared = inner_cutoff*inner_cutoff;
}

void LJ_smoothed::compute_smoothing_constants() {
    double r_out = Kokkos::sqrt(cutoff_squared);
    double cutoff_diff = r_out - inner_cutoff;
    for(int i = 0; i < h_epsilon_mat.extent(0); i++)
    {
        for(int j = 0; j < h_epsilon_mat.extent(0); j++)
        {
            double prefac = 24*h_epsilon_mat(i,j)/inner_cutoff;
            double sigma_frac = h_sigma_mat(i,j)*h_sigma_mat(i,j)*h_sigma_mat(i,j); //sigma^3
            sigma_frac = sigma_frac/(inner_cutoff*inner_cutoff*inner_cutoff); //sigma^3/r_in^3
            sigma_frac = sigma_frac*sigma_frac; // sigma^6/r_in^6

            h_C_1_mat(i,j) = prefac*(2*(sigma_frac*sigma_frac)-sigma_frac);
            h_C_1_mat(j,i) = h_C_1_mat(i,j);

            h_C_2_mat(i,j) = -prefac/inner_cutoff*(26*(sigma_frac*sigma_frac)-7*sigma_frac);
            h_C_2_mat(j,i) = h_C_2_mat(i,j);

            h_C_3_mat(i,j) = -3/(cutoff_diff*cutoff_diff)*(h_C_1_mat(i,j)+2/3*h_C_2_mat(i,j)*cutoff_diff);
            h_C_3_mat(j,i) = h_C_3_mat(i,j);
            
            h_C_4_mat(i,j) = -1/(3*cutoff_diff*cutoff_diff)*(h_C_2_mat(i,j)+2*h_C_3_mat(i,j)*cutoff_diff);
            h_C_4_mat(j,i) = h_C_4_mat(i,j);

            h_C_0_mat(i,j) =  h_C_1_mat(i,j)  *cutoff_diff;
            h_C_0_mat(i,j) += h_C_2_mat(i,j)/2*cutoff_diff*cutoff_diff;
            h_C_0_mat(i,j) += h_C_3_mat(i,j)/3*cutoff_diff*cutoff_diff*cutoff_diff;
            h_C_0_mat(i,j) += h_C_4_mat(i,j)/4*cutoff_diff*cutoff_diff*cutoff_diff*cutoff_diff;
            h_C_0_mat(j,i) = h_C_0_mat(i,j);

            h_U_0_mat(i,j) = 4*h_epsilon_mat(i,j)*(sigma_frac*sigma_frac-sigma_frac)-h_C_0_mat(i,j);
            h_U_0_mat(j,i) = h_U_0_mat(i,j);
        }
    }
    Kokkos::deep_copy(C_0_mat,h_C_0_mat);
    Kokkos::deep_copy(C_1_mat,h_C_1_mat);
    Kokkos::deep_copy(C_2_mat,h_C_2_mat);
    Kokkos::deep_copy(C_3_mat,h_C_3_mat);
    Kokkos::deep_copy(C_4_mat,h_C_4_mat);
    Kokkos::deep_copy(U_0_mat,h_U_0_mat);
}

void LJ_smoothed::init(const particles_instance& particles) {
    L[0] = particles.L[0];
    L[1] = particles.L[1];
    L[2] = particles.L[2];
    inverse_L[0] = particles.inverse_L[0];
    inverse_L[1] = particles.inverse_L[1];
    inverse_L[2] = particles.inverse_L[2];
    inverse_halved_L[0] = particles.inverse_halved_L[0];
    inverse_halved_L[1] = particles.inverse_halved_L[1];
    inverse_halved_L[2] = particles.inverse_halved_L[2];
    cutoff_squared = particles.cutoff_squared;
    h_epsilon_mat = particles.h_epsilon_mat;
    h_sigma_mat = particles.h_sigma_mat;
    // Allocate and copy the device views for epsilon_mat and sigma_mat
    epsilon_mat = Kokkos::View<double**>("epsilon_mat", particles.h_epsilon_mat.extent(0), particles.h_epsilon_mat.extent(1));
    sigma_mat = Kokkos::View<double**>("sigma_mat", particles.h_sigma_mat.extent(0), particles.h_sigma_mat.extent(1));
    // Copy data from host to device memory so its accessible in the kernel
    Kokkos::deep_copy(epsilon_mat, h_epsilon_mat); 
    Kokkos::deep_copy(sigma_mat, h_sigma_mat);

    // allocate and compute smoothing constant matrices
    C_0_mat = Kokkos::View<double**>("C_0_mat", particles.h_epsilon_mat.extent(0), particles.h_epsilon_mat.extent(1));
    h_C_0_mat = Kokkos::create_mirror(C_0_mat);
    C_1_mat = Kokkos::View<double**>("C_1_mat", particles.h_epsilon_mat.extent(0), particles.h_epsilon_mat.extent(1));
    h_C_1_mat = Kokkos::create_mirror(C_1_mat);
    C_2_mat = Kokkos::View<double**>("C_2_mat", particles.h_epsilon_mat.extent(0), particles.h_epsilon_mat.extent(1));
    h_C_2_mat = Kokkos::create_mirror(C_2_mat);
    C_3_mat = Kokkos::View<double**>("C_3_mat", particles.h_epsilon_mat.extent(0), particles.h_epsilon_mat.extent(1));
    h_C_3_mat = Kokkos::create_mirror(C_3_mat);
    C_4_mat = Kokkos::View<double**>("C_4_mat", particles.h_epsilon_mat.extent(0), particles.h_epsilon_mat.extent(1));
    h_C_4_mat = Kokkos::create_mirror(C_4_mat);
    U_0_mat = Kokkos::View<double**>("U_0_mat", particles.h_epsilon_mat.extent(0), particles.h_epsilon_mat.extent(1));
    h_U_0_mat = Kokkos::create_mirror(U_0_mat);
    
    compute_smoothing_constants();
}

double LJ_smoothed::potential(const particles_instance& particles) {
    Kokkos::Timer LJ_timer;
    double result = 0.0;

    // Capture all needed members of particle here to avoid referencing
    // class members that may not be device-safe.
    auto& x = particles.x;
    auto& id = particles.id;
    auto& verlet_list = particles.neighbor_list->verlet_list;
    auto& neighbour_count = particles.neighbor_list->neighbour_count;
    auto& L = this->L;
    auto& inverse_halved_L = this->inverse_halved_L;
    auto& cutoff_squared = this->cutoff_squared;
    auto& sigma_mat = this->sigma_mat;
    auto& epsilon_mat = this->epsilon_mat;

    // Outer parallel_reduce
    Kokkos::parallel_reduce(
        "particles-LJ-potential-verlet-list",
        Kokkos::TeamPolicy<Tag_potential_smoothed>(x.extent(0), Kokkos::AUTO),
        KOKKOS_LAMBDA(const Tag_potential_smoothed, const member_type& teamMember, double& V) {
            const int i = teamMember.league_rank();
            const int type_i = id(i);
            double tmpV = 0.0;

            if (neighbour_count(i) == 0) return;

            // Inner reduction over neighbors
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(teamMember, neighbour_count(i)),
                [&](const int j, double& innerV) {
                    const int particle_j = verlet_list(i, j);
                    const int type_j = id(particle_j);

                    double rx = x(i, 0) - x(particle_j, 0);
                    rx -= int(rx * inverse_halved_L[0]) * L[0];
                    double r2 = rx * rx;

                    double ry = x(i, 1) - x(particle_j, 1);
                    ry -= int(ry * inverse_halved_L[1]) * L[1];
                    r2 += ry * ry;

                    double rz = x(i, 2) - x(particle_j, 2);
                    rz -= int(rz * inverse_halved_L[2]) * L[2];
                    r2 += rz * rz;

                    if (r2 < inner_cutoff_squared) {
                        double sigma = sigma_mat(type_i, type_j);
                        double epsilon = epsilon_mat(type_i, type_j);
                        double sr2 = sigma * sigma / r2;
                        double sr6 = sr2 * sr2 * sr2;
                        // we need to include the x4 now since it is already included
                        // in the smoothing constants and should not be added later
                        innerV += 4*epsilon * sr6 * (sr6 - 1.0);
                        innerV -= U_0_mat(type_i, type_j);
                    } else if (r2 < cutoff_squared) {
                        double r = Kokkos::sqrt(r2);
                        double x = r - inner_cutoff;
                        double x2 = x * x;
                        double x3 = x2 * x;
                        double x4 = x2 * x2;
                        innerV +=
                            C_0_mat(type_i,type_j)
                            - C_1_mat(type_i,type_j) * x
                            - 0.5 * C_2_mat(type_i,type_j) * x2
                            - (1.0/3.0) * C_3_mat(type_i,type_j) * x3
                            - 0.25 * C_4_mat(type_i,type_j) * x4;
                    }
                },
                tmpV);

            // Team leader updates the global potential V
            Kokkos::single(Kokkos::PerTeam(teamMember), [&]() {
                V += tmpV;
            });
        },
    result);
    time_potential += LJ_timer.seconds();
    return result;
}

void LJ_smoothed::force(const particles_instance& particles, type_f& f) {
    Kokkos::Timer LJ_timer;
    // Capture all needed members of "particles" here. We do not want to reference 
    // any members of "particle" directly inside of the kernel, as the class contains
    // functions that are not device safe. This would trigger a lot of compiler warnings.
    auto& x = particles.x;
    auto& id = particles.id;
    auto& verlet_list = particles.neighbor_list->verlet_list;
    auto& neighbour_count = particles.neighbor_list->neighbour_count;
    auto& L = this->L;
    auto& inverse_halved_L = this->inverse_halved_L;
    auto& cutoff_squared = this->cutoff_squared;
    auto& sigma_mat = this->sigma_mat;
    auto& epsilon_mat = this->epsilon_mat;

    // Outer parallel_for
    typedef Kokkos::TeamPolicy<Tag_force_smoothed> team_policy;
    Kokkos::parallel_for(
        "compute_force_smoothed",
        team_policy(x.extent(0), Kokkos::AUTO),
        KOKKOS_LAMBDA(const Tag_force_smoothed, const member_type& teamMember) {
            const int i = teamMember.league_rank();  // Index of the current cell
            const int type_i = id(i);

            if (neighbour_count(i) == 0) return;

            // Loop over all neighbors
            Kokkos::parallel_for(
                Kokkos::TeamThreadRange(teamMember, neighbour_count(i)),
                [&](const int j) {
                    const int particle_j = verlet_list(i, j);
                    const int type_j = id(particle_j);

                    double rx = x(i, 0) - x(particle_j, 0);
                    rx -= int(rx * inverse_halved_L[0]) * L[0];
                    double r2 = rx * rx;

                    double ry = x(i, 1) - x(particle_j, 1);
                    ry -= int(ry * inverse_halved_L[1]) * L[1];
                    r2 += ry * ry;

                    double rz = x(i, 2) - x(particle_j, 2);
                    rz -= int(rz * inverse_halved_L[2]) * L[2];
                    r2 += rz * rz;

                    if (r2 < inner_cutoff_squared) {
                        double sigma = sigma_mat(type_i, type_j);
                        double epsilon = epsilon_mat(type_i, type_j);
                        double sr2 = sigma * sigma / r2;
                        double sr6 = sr2 * sr2 * sr2;
                        sr2 = sr6 * (-sr6 + 0.5) / r2;
                        double force = 48.0 * epsilon * sr2;

                        // Use atomic add to update forces
                        Kokkos::atomic_add(&f(i, 0), force * rx);
                        Kokkos::atomic_add(&f(i, 1), force * ry);
                        Kokkos::atomic_add(&f(i, 2), force * rz);

                        Kokkos::atomic_add(&f(particle_j, 0), -force * rx);
                        Kokkos::atomic_add(&f(particle_j, 1), -force * ry);
                        Kokkos::atomic_add(&f(particle_j, 2), -force * rz);
                    } else if (r2 < cutoff_squared) {
                        double r = Kokkos::sqrt(r2);
                        double rdiff = r - inner_cutoff;
                        double force = C_1_mat(type_i,type_j)+C_2_mat(type_i,type_j)*rdiff;
                        double rdiffsq = rdiff*rdiff; // rdiff^2
                        force += C_3_mat(type_i,type_j)*rdiffsq;
                        rdiff *= rdiffsq; // rdiff^3
                        force += C_4_mat(type_i,type_j)*rdiff;
                        force = force/r;

                        // Use atomic add to update forces
                        Kokkos::atomic_add(&f(i, 0), -force * rx);
                        Kokkos::atomic_add(&f(i, 1), -force * ry);
                        Kokkos::atomic_add(&f(i, 2), -force * rz);

                        Kokkos::atomic_add(&f(particle_j, 0), force * rx);
                        Kokkos::atomic_add(&f(particle_j, 1), force * ry);
                        Kokkos::atomic_add(&f(particle_j, 2), force * rz);
                    }
                });
        });
#ifdef CHEMHMC_ENABLE_DETAILED_TIMING
    Kokkos::fence();
    time_force += LJ_timer.seconds();
#endif
}
