#include "common/aero_common.hpp"
#include <cstdint>

namespace {

using namespace aero;

struct SoAFields {
    int nx_tot = 0, ny_tot = 0, stride = 0;
    AlignedBuffer<double> rho, rhou, rhov, E;
    AlignedBuffer<double> rho0, rhou0, rhov0, E0;
    AlignedBuffer<double> w_rho, w_u, w_v, w_p;
    AlignedBuffer<double> sx_rho, sx_u, sx_v, sx_p;
    AlignedBuffer<double> sy_rho, sy_u, sy_v, sy_p;
    AlignedBuffer<double> fx_rho, fx_rhou, fx_rhov, fx_E;
    AlignedBuffer<double> fy_rho, fy_rhou, fy_rhov, fy_E;
    AlignedBuffer<uint8_t> solid;

    // Persistent halo buffers (no per-step heap allocations)
    AlignedBuffer<double> send_l, recv_l, send_r, recv_r;
    AlignedBuffer<double> send_b, recv_b, send_t, recv_t;

    void allocate(const CartDomain& dom) {
        nx_tot = dom.nx_tot;
        ny_tot = dom.ny_tot;
        // Pad row stride to multiple of 8 doubles (64 bytes)
        stride = ((nx_tot + 7) / 8) * 8;
        size_t n = static_cast<size_t>(stride) * ny_tot;

        rho.allocate(n);    rhou.allocate(n);    rhov.allocate(n);    E.allocate(n);
        rho0.allocate(n);   rhou0.allocate(n);   rhov0.allocate(n);   E0.allocate(n);
        w_rho.allocate(n);  w_u.allocate(n);     w_v.allocate(n);     w_p.allocate(n);
        sx_rho.allocate(n); sx_u.allocate(n);    sx_v.allocate(n);    sx_p.allocate(n);
        sy_rho.allocate(n); sy_u.allocate(n);    sy_v.allocate(n);    sy_p.allocate(n);
        fx_rho.allocate(n); fx_rhou.allocate(n); fx_rhov.allocate(n); fx_E.allocate(n);
        fy_rho.allocate(n); fy_rhou.allocate(n); fy_rhov.allocate(n); fy_E.allocate(n);
        solid.allocate(n);

        size_t x_cnt = static_cast<size_t>(4) * NG * dom.ny_loc;
        size_t y_cnt = static_cast<size_t>(4) * dom.nx_loc * NG;
        send_l.allocate(x_cnt); recv_l.allocate(x_cnt);
        send_r.allocate(x_cnt); recv_r.allocate(x_cnt);
        send_b.allocate(y_cnt); recv_b.allocate(y_cnt);
        send_t.allocate(y_cnt); recv_t.allocate(y_cnt);
    }
};

inline double minmod_branch(double a, double b) {
    if (a * b <= 0.0) return 0.0;
    return (a > 0.0) ? std::min(a, b) : std::max(a, b);
}

// Eliminates std::pow and redundant divisions, but still contains conditional branches
inline void hllc_flux_no_pow(
    double rhoL, double unL, double utL, double pL,
    double rhoR, double unR, double utR, double pR,
    double& f_rho, double& f_un, double& f_ut, double& f_E
) {
    double inv_rL = 1.0 / rhoL;
    double inv_rR = 1.0 / rhoR;
    double cL = std::sqrt(GAMMA * pL * inv_rL);
    double cR = std::sqrt(GAMMA * pR * inv_rR);
    double EL = pL * INV_GM1 + 0.5 * rhoL * (unL * unL + utL * utL);
    double ER = pR * INV_GM1 + 0.5 * rhoR * (unR * unR + utR * utR);

    double wL = std::sqrt(rhoL);
    double wR = std::sqrt(rhoR);
    double inv_w = 1.0 / (wL + wR);

    double HL = (EL + pL) * inv_rL;
    double HR = (ER + pR) * inv_rR;
    double u_hat = (wL * unL + wR * unR) * inv_w;
    double t_hat = (wL * utL + wR * utR) * inv_w;
    double H_hat = (wL * HL + wR * HR) * inv_w;
    double c2_hat = std::max(1e-12, GM1 * (H_hat - 0.5 * (u_hat * u_hat + t_hat * t_hat)));
    double c_hat = std::sqrt(c2_hat);

    double SL = std::min(unL - cL, u_hat - c_hat);
    double SR = std::max(unR + cR, u_hat + c_hat);

    double denom = rhoL * (SL - unL) - rhoR * (SR - unR);
    double S_star = (pR - pL + rhoL * unL * (SL - unL) - rhoR * unR * (SR - unR)) / denom;

    if (SL >= 0.0) {
        f_rho = rhoL * unL;
        f_un  = rhoL * unL * unL + pL;
        f_ut  = rhoL * unL * utL;
        f_E   = (EL + pL) * unL;
    } else if (S_star >= 0.0) {
        double p_star = pL + rhoL * (SL - unL) * (S_star - unL);
        double inv_d = 1.0 / (SL - S_star);
        double rho_s = rhoL * (SL - unL) * inv_d;
        double E_s   = ((SL - unL) * EL - pL * unL + p_star * S_star) * inv_d;
        f_rho = rhoL * unL + SL * (rho_s - rhoL);
        f_un  = rhoL * unL * unL + pL + SL * (rho_s * S_star - rhoL * unL);
        f_ut  = rhoL * unL * utL + SL * (rho_s * utL - rhoL * utL);
        f_E   = (EL + pL) * unL + SL * (E_s - EL);
    } else if (SR >= 0.0) {
        double p_star = pR + rhoR * (SR - unR) * (S_star - unR);
        double inv_d = 1.0 / (SR - S_star);
        double rho_s = rhoR * (SR - unR) * inv_d;
        double E_s   = ((SR - unR) * ER - pR * unR + p_star * S_star) * inv_d;
        f_rho = rhoR * unR + SR * (rho_s - rhoR);
        f_un  = rhoR * unR * unR + pR + SR * (rho_s * S_star - rhoR * unR);
        f_ut  = rhoR * unR * utR + SR * (rho_s * utR - rhoR * utR);
        f_E   = (ER + pR) * unR + SR * (E_s - ER);
    } else {
        f_rho = rhoR * unR;
        f_un  = rhoR * unR * unR + pR;
        f_ut  = rhoR * unR * utR;
        f_E   = (ER + pR) * unR;
    }
}

__attribute__((noinline))
void exchange_halo_blocking(const CartDomain& dom, SoAFields& f) {
    const int s = f.stride;
    const int x_cnt = 4 * NG * dom.ny_loc;
    const int y_cnt = 4 * dom.nx_loc * NG;

    double* __restrict__ rho  = f.rho.data();
    double* __restrict__ rhou = f.rhou.data();
    double* __restrict__ rhov = f.rhov.data();
    double* __restrict__ E    = f.E.data();

    for (int j = 0; j < dom.ny_loc; ++j) {
        int row = (NG + j) * s;
        for (int g = 0; g < NG; ++g) {
            int idx = 4 * (j * NG + g);
            f.send_l[idx + 0] = rho[row + NG + g];
            f.send_l[idx + 1] = rhou[row + NG + g];
            f.send_l[idx + 2] = rhov[row + NG + g];
            f.send_l[idx + 3] = E[row + NG + g];

            int ir = NG + dom.nx_loc - NG + g;
            f.send_r[idx + 0] = rho[row + ir];
            f.send_r[idx + 1] = rhou[row + ir];
            f.send_r[idx + 2] = rhov[row + ir];
            f.send_r[idx + 3] = E[row + ir];
        }
    }

    MPI_Sendrecv(f.send_r.data(), x_cnt, MPI_DOUBLE, dom.nbr_right, 10,
                 f.recv_l.data(), x_cnt, MPI_DOUBLE, dom.nbr_left,  10,
                 dom.cart_comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(f.send_l.data(), x_cnt, MPI_DOUBLE, dom.nbr_left,  11,
                 f.recv_r.data(), x_cnt, MPI_DOUBLE, dom.nbr_right, 11,
                 dom.cart_comm, MPI_STATUS_IGNORE);

    if (dom.nbr_left != MPI_PROC_NULL) {
        for (int j = 0; j < dom.ny_loc; ++j) {
            int row = (NG + j) * s;
            for (int g = 0; g < NG; ++g) {
                int idx = 4 * (j * NG + g);
                rho[row + g]  = f.recv_l[idx + 0];
                rhou[row + g] = f.recv_l[idx + 1];
                rhov[row + g] = f.recv_l[idx + 2];
                E[row + g]    = f.recv_l[idx + 3];
            }
        }
    }
    if (dom.nbr_right != MPI_PROC_NULL) {
        for (int j = 0; j < dom.ny_loc; ++j) {
            int row = (NG + j) * s;
            for (int g = 0; g < NG; ++g) {
                int idx = 4 * (j * NG + g);
                int dst = row + NG + dom.nx_loc + g;
                rho[dst]  = f.recv_r[idx + 0];
                rhou[dst] = f.recv_r[idx + 1];
                rhov[dst] = f.recv_r[idx + 2];
                E[dst]    = f.recv_r[idx + 3];
            }
        }
    }

    for (int g = 0; g < NG; ++g) {
        int rb = (NG + g) * s;
        int rt = (NG + dom.ny_loc - NG + g) * s;
        for (int i = 0; i < dom.nx_loc; ++i) {
            int idx = 4 * (g * dom.nx_loc + i);
            int ii = NG + i;
            f.send_b[idx + 0] = rho[rb + ii];  f.send_b[idx + 1] = rhou[rb + ii];
            f.send_b[idx + 2] = rhov[rb + ii]; f.send_b[idx + 3] = E[rb + ii];
            f.send_t[idx + 0] = rho[rt + ii];  f.send_t[idx + 1] = rhou[rt + ii];
            f.send_t[idx + 2] = rhov[rt + ii]; f.send_t[idx + 3] = E[rt + ii];
        }
    }

    MPI_Sendrecv(f.send_t.data(), y_cnt, MPI_DOUBLE, dom.nbr_top,    12,
                 f.recv_b.data(), y_cnt, MPI_DOUBLE, dom.nbr_bottom, 12,
                 dom.cart_comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(f.send_b.data(), y_cnt, MPI_DOUBLE, dom.nbr_bottom, 13,
                 f.recv_t.data(), y_cnt, MPI_DOUBLE, dom.nbr_top,    13,
                 dom.cart_comm, MPI_STATUS_IGNORE);

    if (dom.nbr_bottom != MPI_PROC_NULL) {
        for (int g = 0; g < NG; ++g) {
            int row = g * s;
            for (int i = 0; i < dom.nx_loc; ++i) {
                int idx = 4 * (g * dom.nx_loc + i);
                int ii = NG + i;
                rho[row + ii]  = f.recv_b[idx + 0];
                rhou[row + ii] = f.recv_b[idx + 1];
                rhov[row + ii] = f.recv_b[idx + 2];
                E[row + ii]    = f.recv_b[idx + 3];
            }
        }
    }
    if (dom.nbr_top != MPI_PROC_NULL) {
        for (int g = 0; g < NG; ++g) {
            int row = (NG + dom.ny_loc + g) * s;
            for (int i = 0; i < dom.nx_loc; ++i) {
                int idx = 4 * (g * dom.nx_loc + i);
                int ii = NG + i;
                rho[row + ii]  = f.recv_t[idx + 0];
                rhou[row + ii] = f.recv_t[idx + 1];
                rhov[row + ii] = f.recv_t[idx + 2];
                E[row + ii]    = f.recv_t[idx + 3];
            }
        }
    }

    apply_physical_bcs_soa(dom, s, rho, rhou, rhov, E);
}

__attribute__((noinline))
void compute_primitives(const CartDomain& dom, SoAFields& f) {
    const int s = f.stride;
    const double* __restrict__ rho  = f.rho.data();
    const double* __restrict__ rhou = f.rhou.data();
    const double* __restrict__ rhov = f.rhov.data();
    const double* __restrict__ E    = f.E.data();
    double* __restrict__ w_rho = f.w_rho.data();
    double* __restrict__ w_u   = f.w_u.data();
    double* __restrict__ w_v   = f.w_v.data();
    double* __restrict__ w_p   = f.w_p.data();

    // Unit-stride j-outer, i-inner traversal
    for (int j = 0; j < dom.ny_tot; ++j) {
        int row = j * s;
        for (int i = 0; i < dom.nx_tot; ++i) {
            int id = row + i;
            double r = rho[id];
            double inv_r = 1.0 / r;
            double u = rhou[id] * inv_r;
            double v = rhov[id] * inv_r;
            double p = GM1 * (E[id] - 0.5 * r * (u * u + v * v));
            w_rho[id] = r;
            w_u[id]   = u;
            w_v[id]   = v;
            w_p[id]   = std::max(1e-12, p);
        }
    }
}

__attribute__((noinline))
void reconstruct_muscl(const CartDomain& dom, SoAFields& f) {
    const int s = f.stride;
    const double* __restrict__ w_rho = f.w_rho.data();
    const double* __restrict__ w_u   = f.w_u.data();
    const double* __restrict__ w_v   = f.w_v.data();
    const double* __restrict__ w_p   = f.w_p.data();
    const uint8_t* __restrict__ solid = f.solid.data();

    double* __restrict__ sx_rho = f.sx_rho.data();
    double* __restrict__ sx_u   = f.sx_u.data();
    double* __restrict__ sx_v   = f.sx_v.data();
    double* __restrict__ sx_p   = f.sx_p.data();
    double* __restrict__ sy_rho = f.sy_rho.data();
    double* __restrict__ sy_u   = f.sy_u.data();
    double* __restrict__ sy_v   = f.sy_v.data();
    double* __restrict__ sy_p   = f.sy_p.data();

    for (int j = NG; j < NG + dom.ny_loc; ++j) {
        int row = j * s;
        for (int i = 1; i < dom.nx_tot - 1; ++i) {
            int id = row + i;
            if (solid[id] || solid[id - 1] || solid[id + 1]) {
                sx_rho[id] = sx_u[id] = sx_v[id] = sx_p[id] = 0.0;
            } else {
                sx_rho[id] = minmod_branch(w_rho[id] - w_rho[id - 1], w_rho[id + 1] - w_rho[id]);
                sx_u[id]   = minmod_branch(w_u[id]   - w_u[id - 1],   w_u[id + 1]   - w_u[id]);
                sx_v[id]   = minmod_branch(w_v[id]   - w_v[id - 1],   w_v[id + 1]   - w_v[id]);
                sx_p[id]   = minmod_branch(w_p[id]   - w_p[id - 1],   w_p[id + 1]   - w_p[id]);
            }
        }
    }

    for (int j = 1; j < dom.ny_tot - 1; ++j) {
        int row = j * s;
        for (int i = NG; i < NG + dom.nx_loc; ++i) {
            int id = row + i;
            if (solid[id] || solid[id - s] || solid[id + s]) {
                sy_rho[id] = sy_u[id] = sy_v[id] = sy_p[id] = 0.0;
            } else {
                sy_rho[id] = minmod_branch(w_rho[id] - w_rho[id - s], w_rho[id + s] - w_rho[id]);
                sy_u[id]   = minmod_branch(w_u[id]   - w_u[id - s],   w_u[id + s]   - w_u[id]);
                sy_v[id]   = minmod_branch(w_v[id]   - w_v[id - s],   w_v[id + s]   - w_v[id]);
                sy_p[id]   = minmod_branch(w_p[id]   - w_p[id - s],   w_p[id + s]   - w_p[id]);
            }
        }
    }
}

__attribute__((noinline))
void compute_flux(const CartDomain& dom, SoAFields& f) {
    const int s = f.stride;
    const double* __restrict__ w_rho  = f.w_rho.data();
    const double* __restrict__ w_u    = f.w_u.data();
    const double* __restrict__ w_v    = f.w_v.data();
    const double* __restrict__ w_p    = f.w_p.data();
    const double* __restrict__ sx_rho = f.sx_rho.data();
    const double* __restrict__ sx_u   = f.sx_u.data();
    const double* __restrict__ sx_v   = f.sx_v.data();
    const double* __restrict__ sx_p   = f.sx_p.data();
    const double* __restrict__ sy_rho = f.sy_rho.data();
    const double* __restrict__ sy_u   = f.sy_u.data();
    const double* __restrict__ sy_v   = f.sy_v.data();
    const double* __restrict__ sy_p   = f.sy_p.data();
    const uint8_t* __restrict__ solid = f.solid.data();

    double* __restrict__ fx_rho  = f.fx_rho.data();
    double* __restrict__ fx_rhou = f.fx_rhou.data();
    double* __restrict__ fx_rhov = f.fx_rhov.data();
    double* __restrict__ fx_E    = f.fx_E.data();
    double* __restrict__ fy_rho  = f.fy_rho.data();
    double* __restrict__ fy_rhou = f.fy_rhou.data();
    double* __restrict__ fy_rhov = f.fy_rhov.data();
    double* __restrict__ fy_E    = f.fy_E.data();

    // Unit-stride X-fluxes
    for (int j = NG; j < NG + dom.ny_loc; ++j) {
        int row = j * s;
        for (int i = NG; i <= NG + dom.nx_loc; ++i) {
            int idR = row + i;
            int idL = idR - 1;
            if (solid[idL] && solid[idR]) {
                fx_rho[idR] = fx_rhou[idR] = fx_rhov[idR] = fx_E[idR] = 0.0;
            } else if (!solid[idL] && solid[idR]) {
                double rL = w_rho[idL], uL = w_u[idL], vL = w_v[idL], pL = w_p[idL];
                hllc_flux_no_pow(rL, uL, vL, pL, rL, -uL, vL, pL,
                                 fx_rho[idR], fx_rhou[idR], fx_rhov[idR], fx_E[idR]);
            } else {
                double rL = w_rho[idL] + 0.5 * sx_rho[idL];
                double uL = w_u[idL]   + 0.5 * sx_u[idL];
                double vL = w_v[idL]   + 0.5 * sx_v[idL];
                double pL = std::max(1e-12, w_p[idL] + 0.5 * sx_p[idL]);
                double rR = w_rho[idR] - 0.5 * sx_rho[idR];
                double uR = w_u[idR]   - 0.5 * sx_u[idR];
                double vR = w_v[idR]   - 0.5 * sx_v[idR];
                double pR = std::max(1e-12, w_p[idR] - 0.5 * sx_p[idR]);
                hllc_flux_no_pow(rL, uL, vL, pL, rR, uR, vR, pR,
                                 fx_rho[idR], fx_rhou[idR], fx_rhov[idR], fx_E[idR]);
            }
        }
    }

    // Unit-stride Y-fluxes
    for (int j = NG; j <= NG + dom.ny_loc; ++j) {
        int row = j * s;
        for (int i = NG; i < NG + dom.nx_loc; ++i) {
            int idT = row + i;
            int idB = idT - s;
            if (solid[idB] && solid[idT]) {
                fy_rho[idT] = fy_rhou[idT] = fy_rhov[idT] = fy_E[idT] = 0.0;
            } else if (solid[idB] && !solid[idT]) {
                double rT = w_rho[idT], uT = w_u[idT], vT = w_v[idT], pT = w_p[idT];
                double fr, fvn, fvt, fe;
                hllc_flux_no_pow(rT, -vT, uT, pT, rT, vT, uT, pT, fr, fvn, fvt, fe);
                fy_rho[idT] = fr; fy_rhou[idT] = fvt; fy_rhov[idT] = fvn; fy_E[idT] = fe;
            } else {
                double rB = w_rho[idB] + 0.5 * sy_rho[idB];
                double uB = w_u[idB]   + 0.5 * sy_u[idB];
                double vB = w_v[idB]   + 0.5 * sy_v[idB];
                double pB = std::max(1e-12, w_p[idB] + 0.5 * sy_p[idB]);
                double rT = w_rho[idT] - 0.5 * sy_rho[idT];
                double uT = w_u[idT]   - 0.5 * sy_u[idT];
                double vT = w_v[idT]   - 0.5 * sy_v[idT];
                double pT = std::max(1e-12, w_p[idT] - 0.5 * sy_p[idT]);
                double fr, fvn, fvt, fe;
                hllc_flux_no_pow(rB, vB, uB, pB, rT, vT, uT, pT, fr, fvn, fvt, fe);
                fy_rho[idT] = fr; fy_rhou[idT] = fvt; fy_rhov[idT] = fvn; fy_E[idT] = fe;
            }
        }
    }
}

__attribute__((noinline))
void update_state(const CartDomain& dom, SoAFields& f, double dt, int stage) {
    const int s = f.stride;
    const double dtdx = dt / dom.dx;
    const double dtdy = dt / dom.dy;

    double* __restrict__ rho  = f.rho.data();
    double* __restrict__ rhou = f.rhou.data();
    double* __restrict__ rhov = f.rhov.data();
    double* __restrict__ E    = f.E.data();
    const double* __restrict__ rho0  = f.rho0.data();
    const double* __restrict__ rhou0 = f.rhou0.data();
    const double* __restrict__ rhov0 = f.rhov0.data();
    const double* __restrict__ E0    = f.E0.data();
    const double* __restrict__ fx_rho  = f.fx_rho.data();
    const double* __restrict__ fx_rhou = f.fx_rhou.data();
    const double* __restrict__ fx_rhov = f.fx_rhov.data();
    const double* __restrict__ fx_E    = f.fx_E.data();
    const double* __restrict__ fy_rho  = f.fy_rho.data();
    const double* __restrict__ fy_rhou = f.fy_rhou.data();
    const double* __restrict__ fy_rhov = f.fy_rhov.data();
    const double* __restrict__ fy_E    = f.fy_E.data();
    const uint8_t* __restrict__ solid  = f.solid.data();

    for (int j = NG; j < NG + dom.ny_loc; ++j) {
        int row = j * s;
        for (int i = NG; i < NG + dom.nx_loc; ++i) {
            int id = row + i;
            if (solid[id]) continue;
            double d_rho  = -dtdx * (fx_rho[id + 1]  - fx_rho[id])  - dtdy * (fy_rho[id + s]  - fy_rho[id]);
            double d_rhou = -dtdx * (fx_rhou[id + 1] - fx_rhou[id]) - dtdy * (fy_rhou[id + s] - fy_rhou[id]);
            double d_rhov = -dtdx * (fx_rhov[id + 1] - fx_rhov[id]) - dtdy * (fy_rhov[id + s] - fy_rhov[id]);
            double d_E    = -dtdx * (fx_E[id + 1]    - fx_E[id])    - dtdy * (fy_E[id + s]    - fy_E[id]);
            if (stage == 0) {
                rho[id]  = rho0[id]  + d_rho;
                rhou[id] = rhou0[id] + d_rhou;
                rhov[id] = rhov0[id] + d_rhov;
                E[id]    = E0[id]    + d_E;
            } else {
                rho[id]  = 0.5 * rho0[id]  + 0.5 * (rho[id]  + d_rho);
                rhou[id] = 0.5 * rhou0[id] + 0.5 * (rhou[id] + d_rhou);
                rhov[id] = 0.5 * rhov0[id] + 0.5 * (rhov[id] + d_rhov);
                E[id]    = 0.5 * E0[id]    + 0.5 * (E[id]    + d_E);
            }
        }
    }
}

__attribute__((noinline))
double compute_dt_and_barrier(const CartDomain& dom, const SoAFields& f, double cfl, double& allreduce_s) {
    const int s = f.stride;
    const double inv_dx = 1.0 / dom.dx;
    const double inv_dy = 1.0 / dom.dy;
    const double* __restrict__ rho   = f.rho.data();
    const double* __restrict__ rhou  = f.rhou.data();
    const double* __restrict__ rhov  = f.rhov.data();
    const double* __restrict__ E     = f.E.data();
    const uint8_t* __restrict__ solid = f.solid.data();

    double dt_loc = 1e30;
    double mass_loc = 0.0;
    for (int j = NG; j < NG + dom.ny_loc; ++j) {
        int row = j * s;
        for (int i = NG; i < NG + dom.nx_loc; ++i) {
            int id = row + i;
            if (solid[id]) continue;
            double r = rho[id];
            double inv_r = 1.0 / r;
            double u = rhou[id] * inv_r;
            double v = rhov[id] * inv_r;
            double p = std::max(1e-12, GM1 * (E[id] - 0.5 * r * (u * u + v * v)));
            double cs = std::sqrt(GAMMA * p * inv_r);
            double rate = (std::fabs(u) + cs) * inv_dx + (std::fabs(v) + cs) * inv_dy;
            dt_loc = std::min(dt_loc, cfl / rate);
            mass_loc += r;
        }
    }
    double t0 = MPI_Wtime();
    double dt_glob = 0.0;
    MPI_Allreduce(&dt_loc, &dt_glob, 1, MPI_DOUBLE, MPI_MIN, dom.cart_comm);
    double mass_glob = 0.0;
    MPI_Allreduce(&mass_loc, &mass_glob, 1, MPI_DOUBLE, MPI_SUM, dom.cart_comm);
    MPI_Barrier(dom.cart_comm);
    allreduce_s += (MPI_Wtime() - t0);
    return dt_glob;
}

} // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    SimConfig cfg;
    cfg.version = "v1_soa_memory";
    parse_args(argc, argv, cfg);

    CartDomain dom = init_cart_domain(MPI_COMM_WORLD, cfg);
    SoAFields f;
    f.allocate(dom);

    const int s = f.stride;
    for (int j = 0; j < dom.ny_tot; ++j) {
        int row = j * s;
        for (int i = 0; i < dom.nx_tot; ++i) {
            int id = row + i;
            bool is_sol = dom.is_solid_local(i, j);
            f.solid[id] = is_sol ? 1 : 0;
            if (is_sol) {
                f.rho[id] = RHO_SOLID; f.rhou[id] = 0.0; f.rhov[id] = 0.0; f.E[id] = E_SOLID;
            } else {
                f.rho[id] = RHO_INF; f.rhou[id] = RHO_INF * U_INF; f.rhov[id] = 0.0; f.E[id] = E_INF;
            }
            f.rho0[id] = f.rho[id]; f.rhou0[id] = f.rhou[id]; f.rhov0[id] = f.rhov[id]; f.E0[id] = f.E[id];
        }
    }

    MPI_Barrier(dom.cart_comm);
    TimingMetrics tm;
    double t_start = MPI_Wtime();
    double t_curr = 0.0;
    int step = 0;

    while (true) {
        if (cfg.steps > 0 && step >= cfg.steps) break;
        if (cfg.steps <= 0 && cfg.t_end > 0.0 && t_curr >= cfg.t_end) break;

        double dt = compute_dt_and_barrier(dom, f, cfg.cfl, tm.allreduce_s);
        if (cfg.steps <= 0 && cfg.t_end > 0.0 && t_curr + dt > cfg.t_end) {
            dt = cfg.t_end - t_curr;
        }

        for (int j = NG; j < NG + dom.ny_loc; ++j) {
            int row = j * s;
            std::memcpy(f.rho0.data()  + row + NG, f.rho.data()  + row + NG, dom.nx_loc * sizeof(double));
            std::memcpy(f.rhou0.data() + row + NG, f.rhou.data() + row + NG, dom.nx_loc * sizeof(double));
            std::memcpy(f.rhov0.data() + row + NG, f.rhov.data() + row + NG, dom.nx_loc * sizeof(double));
            std::memcpy(f.E0.data()    + row + NG, f.E.data()    + row + NG, dom.nx_loc * sizeof(double));
        }

        for (int stage = 0; stage < 2; ++stage) {
            double t0 = MPI_Wtime();
            exchange_halo_blocking(dom, f);
            double t1 = MPI_Wtime();
            compute_primitives(dom, f);
            reconstruct_muscl(dom, f);
            double t2 = MPI_Wtime();
            compute_flux(dom, f);
            double t3 = MPI_Wtime();
            update_state(dom, f, dt, stage);
            double t4 = MPI_Wtime();

            tm.halo_s   += (t1 - t0);
            tm.recon_s  += (t2 - t1);
            tm.flux_s   += (t3 - t2);
            tm.update_s += (t4 - t3);
        }

        t_curr += dt;
        ++step;
    }

    MPI_Barrier(dom.cart_comm);
    tm.total_wall_s = MPI_Wtime() - t_start;

    finalize_diagnostics_and_snapshot_soa(
        dom, cfg, s, 1, step, t_curr, tm,
        f.rho.data(), f.rhou.data(), f.rhov.data(), f.E.data()
    );

    MPI_Comm_free(&dom.cart_comm);
    MPI_Finalize();
    return 0;
}
