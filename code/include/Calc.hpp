#ifndef CALC_HPP
#define CALC_HPP
#include "global.hpp"

class particles_instance;

class Calc {
public:
    double time_potential = 0.0;
    double time_force = 0.0;
    std::string name;

    virtual void init(const particles_instance& particles) = 0;
    virtual double potential(const particles_instance& particles) = 0;
    virtual void force(const particles_instance& particles, type_f& f) = 0;
    void print_timings() {
#ifdef CHEMHMC_ENABLE_DETAILED_TIMING
    printf("time for %s potential: %.6g  s\n", name.c_str(), time_potential);
    printf("time for %s force: %.6g  s\n", name.c_str(), time_force);
#endif
    }
    virtual ~Calc() = default;
};
#endif
