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

void LJ::init(const particles_instance& particles) {
    std::cout << particles.N << std::endl;
    h_epsilon_mat = particles.h_epsilon_mat;
    h_sigma_mat = particles.h_sigma_mat;
    // Allocate and copy the device views for epsilon_mat and sigma_mat
    epsilon_mat = Kokkos::View<double**>("epsilon_mat", particles.h_epsilon_mat.extent(0), particles.h_epsilon_mat.extent(1));
    sigma_mat = Kokkos::View<double**>("sigma_mat", particles.h_sigma_mat.extent(0), particles.h_sigma_mat.extent(1));
    // Copy data from host to device memory so its accessible in the kernel
    Kokkos::deep_copy(epsilon_mat, h_epsilon_mat); 
    Kokkos::deep_copy(sigma_mat, h_sigma_mat);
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
}

double LJ::potential(const particles_instance& particles) {
    double result;
    // Capture all needed members of particle here. We do not want to reference 
    // any members of particles directly inside of the kernel, as the class contains
    // functions that are not device safe. This would trigger a lot of compiler warnings.
    auto& x = particles.x;
    auto& id = particles.id;
    auto& L = this->L;
    auto& inverse_halved_L = this->inverse_halved_L;
    auto& cutoff_squared = this->cutoff_squared;
    auto& sigma_mat = this->sigma_mat;
    auto& epsilon_mat = this->epsilon_mat;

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
                            double sigma = sigma_mat(type_i, type_j);
                            double epsilon = epsilon_mat(type_i, type_j);
                            double sr2 = sigma * sigma / r2;
                            double sr6 = sr2 * sr2 * sr2;
                            innerV += epsilon * sr6 * (sr6 - 1.0);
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

    return 4.0 * result;
}

void LJ::force(const particles_instance& particles, type_f& f) {
    // Capture all needed members of particle here. We do not want to reference 
    // any members of particle directly inside of the kernel, as the class contains
    // functions that are not device safe. This would trigger a lot of compiler warnings.
    auto& x = particles.x;
    auto& id = particles.id;
    auto& L = this->L;
    auto& inverse_halved_L = this->inverse_halved_L;
    auto& cutoff_squared = this->cutoff_squared;
    auto& sigma_mat = this->sigma_mat;
    auto& epsilon_mat = this->epsilon_mat;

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
                        double sr2 = sigma_mat(type_i, type_j) * sigma_mat(type_i, type_j) / r2;
                        double sr6 = sr2 * sr2 * sr2;
                        sr2 = sr6 * (-sr6 + 0.5) / r2;
                        double force = 48.0 * epsilon_mat(type_i, type_j) * sr2;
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
    if (doc["LJ"]["shift_potential"]) shift_potential = true;
}

void LJ_verlet::compute_potential_shifts(double cutoff_squared) {
    for (size_t i = 0; i < h_shift_mat.extent(0); ++i) {
        for (size_t j = 0; j < h_shift_mat.extent(1); ++j) {
            const double sigma = h_sigma_mat(i, j);
            const double epsilon = h_epsilon_mat(i, j);
            const double sr2 = sigma * sigma / cutoff_squared;
            const double sr6 = sr2 * sr2 * sr2;
            // factor of 4 is added later in potential()
            h_shift_mat(i, j) = epsilon * sr6 * (sr6 - 1.0);
        }
    }
    Kokkos::deep_copy(shift_mat, h_shift_mat);
}

void LJ_verlet::init(const particles_instance& particles) {
    std::cout << particles.N << std::endl;
    h_epsilon_mat = particles.h_epsilon_mat;
    h_sigma_mat = particles.h_sigma_mat;
    // Allocate and copy the device views for epsilon_mat and sigma_mat
    epsilon_mat = Kokkos::View<double**>("epsilon_mat", particles.h_epsilon_mat.extent(0), particles.h_epsilon_mat.extent(1));
    sigma_mat = Kokkos::View<double**>("sigma_mat", particles.h_sigma_mat.extent(0), particles.h_sigma_mat.extent(1));
    // Copy data from host to device memory so its accessible in the kernel
    Kokkos::deep_copy(epsilon_mat, h_epsilon_mat); 
    Kokkos::deep_copy(sigma_mat, h_sigma_mat);

    // If shift mat is requested we set it up now and compute its values
    if (shift_potential) {
        shift_mat = Kokkos::View<double**>("h_LJ_shift_mat", particles.h_sigma_mat.extent(0), particles.h_sigma_mat.extent(1));
        h_shift_mat = Kokkos::create_mirror(shift_mat);
        compute_potential_shifts(particles.cutoff_squared);
    }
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
}

double LJ_verlet::potential(const particles_instance& particles) {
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
    auto& shift_mat = this->shift_mat;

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
                        double sigma = sigma_mat(type_i, type_j);
                        double epsilon = epsilon_mat(type_i, type_j);
                        double sr2 = sigma * sigma / r2;
                        double sr6 = sr2 * sr2 * sr2;
                        innerV += epsilon * sr6 * (sr6 - 1.0);
                        if (shift_potential) innerV -= shift_mat(type_i, type_j);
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
    return 4.0 * result;
}

void LJ_verlet::force(const particles_instance& particles, type_f& f) {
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
    Kokkos::fence();
    time_force += LJ_timer.seconds();
}