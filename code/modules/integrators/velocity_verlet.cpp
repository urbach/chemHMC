#include "velocity_verlet.hpp"

VELOCITY_VERLET::VELOCITY_VERLET(YAML::Node doc, params_class params) : integrator_type(doc, params) {}

void VELOCITY_VERLET::integrate() {
    calc_manager->compute_force();
    for (size_t i = 0; i < steps; i++) {
        particles->update_momenta(dt / 2.);
        particles->update_positions(dt);
        update_neighbor_list();
        calc_manager->compute_force();
        particles->update_momenta(dt / 2.);
    }
}
