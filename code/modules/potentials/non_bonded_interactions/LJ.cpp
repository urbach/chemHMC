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
                        double r2inv = 1.0 / r2;
                        double r6inv = r2inv * r2inv * r2inv;
                        double force = r6inv * (force_coeff6(type_i, type_j) - force_coeff12(type_i, type_j) * r6inv) * r2inv;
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
                        double r2inv = 1.0 / r2;
                        double r6inv = r2inv * r2inv * r2inv;
                        innerV += r6inv * (potential_coeff12(type_i, type_j) * r6inv - potential_coeff6(type_i, type_j));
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
                        double r2inv = 1.0 / r2;
                        double r6inv = r2inv * r2inv * r2inv;
                        double force = r6inv * (force_coeff6(type_i, type_j) - force_coeff12(type_i, type_j) * r6inv) * r2inv;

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
#ifdef CHEMHMC_ENABLE_DETAILED_TIMING
    Kokkos::fence();
    time_force += LJ_timer.seconds();
#endif
}
