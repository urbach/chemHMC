#include "Neighbor_list.hpp"
#include "particles.hpp"
#include <algorithm>
#include <cmath>

void Neighbor_list_cell::build_verlet_list(particles_instance& particles) {
    if (particles.bonds_ptr) {
        Neighbor_list_bonds::build_verlet_list(particles);
    } else {
        Neighbor_list::build_verlet_list(particles);
    }
}

void Neighbor_list_cell::build_initial_verlet_list(particles_instance& particles) {
    build(particles);
}

void Neighbor_list_cell::build(particles_instance& particles) {
    auto& x = particles.x;
    auto& neighbour_count = this->neighbour_count;
    auto& verlet_list = this->verlet_list;
    const int N = particles.N;
    const double cutoff_squared = neighbor_cutoff_squared;

    if (cutoff_squared == 0.0) {
        Kokkos::deep_copy(neighbour_count, 0);
        record_build(particles);
        return;
    }

    const double cutoff = std::sqrt(cutoff_squared);
    const Kokkos::Array<double, dim_space> L{particles.L[0], particles.L[1], particles.L[2]};
    const Kokkos::Array<double, dim_space> ihL{
        particles.inverse_halved_L[0], particles.inverse_halved_L[1], particles.inverse_halved_L[2]
    };
    Kokkos::Array<int, dim_space> cells;
    Kokkos::Array<int, dim_space> stencil;
    for (int d = 0; d < dim_space; ++d) {
        cells[d] = std::max(1, int(L[d] / cutoff));
        stencil[d] = std::min(3, cells[d]);
    }

    auto& head = this->head;
    auto& next = this->next;
    auto& atom_cell = this->atom_cell;
    if (head.extent(0) != cells[0] || head.extent(1) != cells[1] || head.extent(2) != cells[2]) {
        head = Kokkos::View<int***>("cell_head", cells[0], cells[1], cells[2]);
    }
    if (next.extent(0) != N) {
        next = Kokkos::View<int*>("cell_next", N);
        atom_cell = Kokkos::View<int*[dim_space]>("atom_cell", N);
    }
    Kokkos::deep_copy(head, -1);

    Kokkos::parallel_for(
        "bin_verlet_particles",
        Kokkos::RangePolicy(0, N),
        KOKKOS_LAMBDA(const int i) {
            for (int d = 0; d < dim_space; ++d) {
                const double scaled = x(i,d) / L[d];
                const double wrapped = scaled - Kokkos::floor(scaled);
                atom_cell(i,d) = Kokkos::min(int(wrapped * cells[d]), cells[d] - 1);
            }
            next(i) = Kokkos::atomic_exchange(&head(atom_cell(i,0), atom_cell(i,1), atom_cell(i,2)), i);
        });

    Kokkos::parallel_for(
        "populate_cell_verlet_list",
        Kokkos::RangePolicy(0, N),
        KOKKOS_LAMBDA(const int i) {
            const double xi0 = x(i,0), xi1 = x(i,1), xi2 = x(i,2);
            int count = 0;
            // Visit each neighboring cell once, even when an axis has fewer than three cells.
            for (int a = 0; a < stencil[0]; ++a) {
                const int cx = (atom_cell(i,0) + a - 1 + cells[0]) % cells[0];
                for (int b = 0; b < stencil[1]; ++b) {
                    const int cy = (atom_cell(i,1) + b - 1 + cells[1]) % cells[1];
                    for (int c = 0; c < stencil[2]; ++c) {
                        const int cz = (atom_cell(i,2) + c - 1 + cells[2]) % cells[2];
                        for (int j = head(cx,cy,cz); j != -1; j = next(j)) {
                            if (j <= i) continue;
                            double dx = xi0 - x(j,0);
                            dx -= int(dx * ihL[0]) * L[0];
                            double dy = xi1 - x(j,1);
                            dy -= int(dy * ihL[1]) * L[1];
                            double dz = xi2 - x(j,2);
                            dz -= int(dz * ihL[2]) * L[2];

                            if (dx*dx + dy*dy + dz*dz >= cutoff_squared) continue;
                            if (count >= verlet_list.extent(1)) {
                                Kokkos::abort("Verlet list capacity exceeded. Increase particles.MaxNeighbors.");
                            }
                            verlet_list(i,count++) = j;
                        }
                    }
                }
            }
            neighbour_count(i) = count;
        });
    record_build(particles);
}
