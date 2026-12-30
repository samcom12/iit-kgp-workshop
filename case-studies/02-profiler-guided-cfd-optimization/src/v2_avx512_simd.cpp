#include "common/aero_common.hpp"
#include <algorithm>
#include <cstdint>

namespace {

using namespace aero;

struct SoASimdFields {
    int nx_tot = 0, ny_tot = 0, stride = 0;
    AlignedBuffer<double> rho, rhou, rhov, E;
    AlignedBuffer<double> rho0, rhou0, rhov0, E0;
    AlignedBuffer<double> w_rho, w_u, w_v, w_p;
    AlignedBuffer<double> sx_rho, sx_u, sx_v, sx_p;
    AlignedBuffer<double> sy_rho, sy_u, sy_v, sy_p;

    // 1D L1-resident row buffers for fused flux-update (no full-grid fx/fy DRAM arrays)
    AlignedBuffer<double> fx_r, fx_ru, fx_rv, fx_e;
    AlignedBuffer<double> fy_buf0_r, fy_buf0_ru, fy_buf0_rv, fy_buf0_e;
    AlignedBuffer<double> fy_buf1_r, fy_buf1_ru, fy_buf1_rv, fy_buf1_e;

    // Persistent halo buffers
    AlignedBuffer<double> send_l, recv_l, send_r, recv_r;
    AlignedBuffer<double> send_b, recv_b, send_t, recv_t;

    void allocate(const CartDomain& dom) {
        nx_tot = dom.nx_tot;
        ny_tot = dom.ny_tot;
        stride = ((nx_tot + 7) / 8) * 8; // 64-byte aligned rows
        size_t n = static_cast<size_t>(stride) * ny_tot;

        rho.allocate(n);    rhou.allocate(n);    rhov.allocate(n);    E.allocate(n);
        rho0.allocate(n);   rhou0.allocate(n);   rhov0.allocate(n);   E0.allocate(n);
        w_rho.allocate(n);  w_u.allocate(n);     w_v.allocate(n);     w_p.allocate(n);
        sx_rho.allocate(n); sx_u.allocate(n);    sx_v.allocate(n);    sx_p.allocate(n);
        sy_rho.allocate(n); sy_u.allocate(n);    sy_v.allocate(n);    sy_p.allocate(n);

        size_t row_sz = static_cast<size_t>(stride) + 8;
        fx_r.allocate(row_sz);      fx_ru.allocate(row_sz);
        fx_rv.allocate(row_sz);     fx_e.allocate(row_sz);
        fy_buf0_r.allocate(row_sz); fy_buf0_ru.allocate(row_sz);
        fy_buf0_rv.allocate(row_sz);fy_buf0_e.allocate(row_sz);
        fy_buf1_r.allocate(row_sz); fy_buf1_ru.allocate(row_sz);
        fy_buf1_rv.allocate(row_sz);fy_buf1_e.allocate(row_sz);

        size_t x_cnt = static_cast<size_t>(4) * NG * dom.ny_loc;
        size_t y_cnt = static_cast<size_t>(4) * dom.nx_loc * NG;
        send_l.allocate(x_cnt); recv_l.allocate(x_cnt);
        send_r.allocate(x_cnt); recv_r.allocate(x_cnt);
        send_b.allocate(y_cnt); recv_b.allocate(y_cnt);
        send_t.allocate(y_cnt); recv_t.allocate(y_cnt);
    }
};

#pragma omp declare simd
inline double minmod_branchless(double a, double b) {
    double mag = (a > 0.0) ? std::fmin(a, b) : std::fmax(a, b);
    return (a * b > 0.0) ? mag : 0.0;
}

// Branchless AVX-512 friendly HLLC Riemann solver
#pragma omp declare simd
inline void hllc_flux_branchless(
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
    double c2_hat = std::fmax(1e-12, GM1 * (H_hat - 0.5 * (u_hat * u_hat + t_hat * t_hat)));
    double c_hat = std::sqrt(c2_hat);

    double SL = std::fmin(unL - cL, u_hat - c_hat);
    double SR = std::fmax(unR + cR, u_hat + c_hat);

    double denom = rhoL * (SL - unL) - rhoR * (SR - unR);
    double S_star = (pR - pL + rhoL * unL * (SL - unL) - rhoR * unR * (SR - unR)) / denom;

    double fL_r = rhoL * unL;
    double fL_u = fL_r * unL + pL;
    double fL_t = fL_r * utL;
    double fL_E = (EL + pL) * unL;

    double fR_r = rhoR * unR;
    double fR_u = fR_r * unR + pR;
    double fR_t = fR_r * utR;
    double fR_E = (ER + pR) * unR;

    double dL = SL - S_star;
    double inv_dL = (std::fabs(dL) > 1e-30) ? (1.0 / dL) : 0.0;
    double p_sL   = pL + rhoL * (SL - unL) * (S_star - unL);
    double rho_sL = rhoL * (SL - unL) * inv_dL;
    double E_sL   = ((SL - unL) * EL - pL * unL + p_sL * S_star) * inv_dL;
    double fLs_r  = fL_r + SL * (rho_sL - rhoL);
    double fLs_u  = fL_u + SL * (rho_sL * S_star - fL_r);
    double fLs_t  = fL_t + SL * (rho_sL * utL - rhoL * utL);
    double fLs_E  = fL_E + SL * (E_sL - EL);

    double dR = SR - S_star;
    double inv_dR = (std::fabs(dR) > 1e-30) ? (1.0 / dR) : 0.0;
    double p_sR   = pR + rhoR * (SR - unR) * (S_star - unR);
    double rho_sR = rhoR * (SR - unR) * inv_dR;
    double E_sR   = ((SR - unR) * ER - pR * unR + p_sR * S_star) * inv_dR;
    double fRs_r  = fR_r + SR * (rho_sR - rhoR);
    double fRs_u  = fR_u + SR * (rho_sR * S_star - fR_r);
    double fRs_t  = fR_t + SR * (rho_sR * utR - rhoR * utR);
    double fRs_E  = fR_E + SR * (E_sR - ER);

    bool c_SL  = (SL >= 0.0);
    bool c_Ss  = (S_star >= 0.0);
    bool c_SR  = (SR >= 0.0);

    double l_r = c_SL ? fL_r : fLs_r;
    double l_u = c_SL ? fL_u : fLs_u;
    double l_t = c_SL ? fL_t : fLs_t;
    double l_E = c_SL ? fL_E : fLs_E;

    double r_r = c_SR ? fRs_r : fR_r;
    double r_u = c_SR ? fRs_u : fR_u;
    double r_t = c_SR ? fRs_t : fR_t;
    double r_E = c_SR ? fRs_E : fR_E;

    f_rho = c_Ss ? l_r : r_r;
    f_un  = c_Ss ? l_u : r_u;
    f_ut  = c_Ss ? l_t : r_t;
    f_E   = c_Ss ? l_E : r_E;
}

__attribute__((noinline))
void exchange_halo_blocking(const CartDomain& dom, SoASimdFields& f) {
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
void compute_primitives(const CartDomain& dom, SoASimdFields& f) {
    const int s = f.stride;
    const double* __restrict__ rho  = f.rho.data();
    const double* __restrict__ rhou = f.rhou.data();
    const double* __restrict__ rhov = f.rhov.data();
    const double* __restrict__ E    = f.E.data();
    double* __restrict__ w_rho = f.w_rho.data();
    double* __restrict__ w_u   = f.w_u.data();
    double* __restrict__ w_v   = f.w_v.data();
    double* __restrict__ w_p   = f.w_p.data();

    for (int j = 0; j < dom.ny_tot; ++j) {
        int row = j * s;
        #pragma omp simd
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
            w_p[id]   = std::fmax(1e-12, p);
        }
    }
}

__attribute__((noinline))
void reconstruct_muscl(const CartDomain& dom, SoASimdFields& f) {
    const int s = f.stride;
    const double* __restrict__ w_rho = f.w_rho.data();
    const double* __restrict__ w_u   = f.w_u.data();
    const double* __restrict__ w_v   = f.w_v.data();
    const double* __restrict__ w_p   = f.w_p.data();

    double* __restrict__ sx_rho = f.sx_rho.data();
    double* __restrict__ sx_u   = f.sx_u.data();
    double* __restrict__ sx_v   = f.sx_v.data();
    double* __restrict__ sx_p   = f.sx_p.data();
    double* __restrict__ sy_rho = f.sy_rho.data();
    double* __restrict__ sy_u   = f.sy_u.data();
    double* __restrict__ sy_v   = f.sy_v.data();
    double* __restrict__ sy_p   = f.sy_p.data();

    // Branchless SIMD slope computation over full rows
    for (int j = NG; j < NG + dom.ny_loc; ++j) {
        int row = j * s;
        #pragma omp simd
        for (int i = 1; i < dom.nx_tot - 1; ++i) {
            int id = row + i;
            sx_rho[id] = minmod_branchless(w_rho[id] - w_rho[id - 1], w_rho[id + 1] - w_rho[id]);
            sx_u[id]   = minmod_branchless(w_u[id]   - w_u[id - 1],   w_u[id + 1]   - w_u[id]);
            sx_v[id]   = minmod_branchless(w_v[id]   - w_v[id - 1],   w_v[id + 1]   - w_v[id]);
            sx_p[id]   = minmod_branchless(w_p[id]   - w_p[id - 1],   w_p[id + 1]   - w_p[id]);
        }
    }

    for (int j = 1; j < dom.ny_tot - 1; ++j) {
        int row = j * s;
        #pragma omp simd
        for (int i = NG; i < NG + dom.nx_loc; ++i) {
            int id = row + i;
            sy_rho[id] = minmod_branchless(w_rho[id] - w_rho[id - s], w_rho[id + s] - w_rho[id]);
            sy_u[id]   = minmod_branchless(w_u[id]   - w_u[id - s],   w_u[id + s]   - w_u[id]);
            sy_v[id]   = minmod_branchless(w_v[id]   - w_v[id - s],   w_v[id + s]   - w_v[id]);
            sy_p[id]   = minmod_branchless(w_p[id]   - w_p[id - s],   w_p[id + s]   - w_p[id]);
        }
    }

    // 1D boundary strip slope zeroing along step faces (outside SIMD loops)
    const int i_step_loc = NG + (dom.step_i_glob - dom.i0);
    const int j_step_loc = NG + (dom.step_j_glob - dom.j0);

    for (int j = NG; j < std::min(NG + dom.ny_loc, j_step_loc); ++j) {
        int row = j * s;
        if (i_step_loc - 1 >= 1 && i_step_loc - 1 < dom.nx_tot - 1) {
            int id = row + i_step_loc - 1;
            sx_rho[id] = sx_u[id] = sx_v[id] = sx_p[id] = 0.0;
        }
        int i_start = std::max(1, i_step_loc);
        for (int i = i_start; i < dom.nx_tot - 1; ++i) {
            int id = row + i;
            sx_rho[id] = sx_u[id] = sx_v[id] = sx_p[id] = 0.0;
        }
    }

    int i_wall_start = std::max(NG, i_step_loc);
    if (i_wall_start < NG + dom.nx_loc) {
        if (j_step_loc >= 1 && j_step_loc < dom.ny_tot - 1) {
            int row = j_step_loc * s;
            for (int i = i_wall_start; i < NG + dom.nx_loc; ++i) {
                int id = row + i;
                sy_rho[id] = sy_u[id] = sy_v[id] = sy_p[id] = 0.0;
            }
        }
        int j_end = std::min(dom.ny_tot - 1, j_step_loc);
        for (int j = 1; j < j_end; ++j) {
            int row = j * s;
            for (int i = i_wall_start; i < NG + dom.nx_loc; ++i) {
                int id = row + i;
                sy_rho[id] = sy_u[id] = sy_v[id] = sy_p[id] = 0.0;
            }
        }
    }
}

// Compute one row of Y-fluxes at face j - 1/2 into L1 buffer
inline void compute_yflux_row(
    const CartDomain& dom,
    const SoASimdFields& f,
    int j,
    double* __restrict__ fy_r,
    double* __restrict__ fy_ru,
    double* __restrict__ fy_rv,
    double* __restrict__ fy_e
) {
    const int s = f.stride;
    const int rowT = j * s;
    const int rowB = (j - 1) * s;

    const double* __restrict__ w_rho  = f.w_rho.data();
    const double* __restrict__ w_u    = f.w_u.data();
    const double* __restrict__ w_v    = f.w_v.data();
    const double* __restrict__ w_p    = f.w_p.data();
    const double* __restrict__ sy_rho = f.sy_rho.data();
    const double* __restrict__ sy_u   = f.sy_u.data();
    const double* __restrict__ sy_v   = f.sy_v.data();
    const double* __restrict__ sy_p   = f.sy_p.data();

    #pragma omp simd
    for (int i = NG; i < NG + dom.nx_loc; ++i) {
        int idB = rowB + i;
        int idT = rowT + i;
        double rB = w_rho[idB] + 0.5 * sy_rho[idB];
        double uB = w_u[idB]   + 0.5 * sy_u[idB];
        double vB = w_v[idB]   + 0.5 * sy_v[idB];
        double pB = std::fmax(1e-12, w_p[idB] + 0.5 * sy_p[idB]);

        double rT = w_rho[idT] - 0.5 * sy_rho[idT];
        double uT = w_u[idT]   - 0.5 * sy_u[idT];
        double vT = w_v[idT]   - 0.5 * sy_v[idT];
        double pT = std::fmax(1e-12, w_p[idT] - 0.5 * sy_p[idT]);

        double fr, fvn, fvt, fe;
        hllc_flux_branchless(rB, vB, uB, pB, rT, vT, uT, pT, fr, fvn, fvt, fe);
        fy_r[i]  = fr;
        fy_ru[i] = fvt;
        fy_rv[i] = fvn;
        fy_e[i]  = fe;
    }

    // 1D strip correction if face j - 1/2 is the horizontal step top wall
    const int jg = dom.j0 + (j - NG);
    if (jg == dom.step_j_glob) {
        const int i_step_loc = NG + (dom.step_i_glob - dom.i0);
        const int i_start = std::max(NG, i_step_loc);
        for (int i = i_start; i < NG + dom.nx_loc; ++i) {
            int idT = rowT + i;
            double rT = w_rho[idT], uT = w_u[idT], vT = w_v[idT], pT = w_p[idT];
            double fr, fvn, fvt, fe;
            hllc_flux_branchless(rT, -vT, uT, pT, rT, vT, uT, pT, fr, fvn, fvt, fe);
            fy_r[i]  = fr;
            fy_ru[i] = fvt;
            fy_rv[i] = fvn;
            fy_e[i]  = fe;
        }
    }
}

__attribute__((noinline))
void fused_flux_update(const CartDomain& dom, SoASimdFields& f, double dt, int stage) {
    const int s = f.stride;
    const double dtdx = dt / dom.dx;
    const double dtdy = dt / dom.dy;

    const double* __restrict__ w_rho  = f.w_rho.data();
    const double* __restrict__ w_u    = f.w_u.data();
    const double* __restrict__ w_v    = f.w_v.data();
    const double* __restrict__ w_p    = f.w_p.data();
    const double* __restrict__ sx_rho = f.sx_rho.data();
    const double* __restrict__ sx_u   = f.sx_u.data();
    const double* __restrict__ sx_v   = f.sx_v.data();
    const double* __restrict__ sx_p   = f.sx_p.data();

    double* __restrict__ rho  = f.rho.data();
    double* __restrict__ rhou = f.rhou.data();
    double* __restrict__ rhov = f.rhov.data();
    double* __restrict__ E    = f.E.data();
    const double* __restrict__ rho0  = f.rho0.data();
    const double* __restrict__ rhou0 = f.rhou0.data();
    const double* __restrict__ rhov0 = f.rhov0.data();
    const double* __restrict__ E0    = f.E0.data();

    double* __restrict__ fx_r  = f.fx_r.data();
    double* __restrict__ fx_ru = f.fx_ru.data();
    double* __restrict__ fx_rv = f.fx_rv.data();
    double* __restrict__ fx_e  = f.fx_e.data();

    double* fy_prev_r  = f.fy_buf0_r.data();
    double* fy_prev_ru = f.fy_buf0_ru.data();
    double* fy_prev_rv = f.fy_buf0_rv.data();
    double* fy_prev_e  = f.fy_buf0_e.data();

    double* fy_curr_r  = f.fy_buf1_r.data();
    double* fy_curr_ru = f.fy_buf1_ru.data();
    double* fy_curr_rv = f.fy_buf1_rv.data();
    double* fy_curr_e  = f.fy_buf1_e.data();

    const int i_step_loc = NG + (dom.step_i_glob - dom.i0);
    const bool has_vwall = (i_step_loc >= NG && i_step_loc <= NG + dom.nx_loc);

    compute_yflux_row(dom, f, NG, fy_prev_r, fy_prev_ru, fy_prev_rv, fy_prev_e);

    for (int j = NG; j < NG + dom.ny_loc; ++j) {
        const int row = j * s;
        const int jg  = dom.j0 + (j - NG);

        // 1) Vectorized X-fluxes into L1 buffer
        #pragma omp simd
        for (int i = NG; i <= NG + dom.nx_loc; ++i) {
            int idR = row + i;
            int idL = idR - 1;
            double rL = w_rho[idL] + 0.5 * sx_rho[idL];
            double uL = w_u[idL]   + 0.5 * sx_u[idL];
            double vL = w_v[idL]   + 0.5 * sx_v[idL];
            double pL = std::fmax(1e-12, w_p[idL] + 0.5 * sx_p[idL]);

            double rR = w_rho[idR] - 0.5 * sx_rho[idR];
            double uR = w_u[idR]   - 0.5 * sx_u[idR];
            double vR = w_v[idR]   - 0.5 * sx_v[idR];
            double pR = std::fmax(1e-12, w_p[idR] - 0.5 * sx_p[idR]);

            hllc_flux_branchless(rL, uL, vL, pL, rR, uR, vR, pR,
                                 fx_r[i], fx_ru[i], fx_rv[i], fx_e[i]);
        }

        if (has_vwall && jg < dom.step_j_glob) {
            int idL = row + i_step_loc - 1;
            double rL = w_rho[idL], uL = w_u[idL], vL = w_v[idL], pL = w_p[idL];
            hllc_flux_branchless(rL, uL, vL, pL, rL, -uL, vL, pL,
                                 fx_r[i_step_loc], fx_ru[i_step_loc],
                                 fx_rv[i_step_loc], fx_e[i_step_loc]);
        }

        // 2) Vectorized top Y-fluxes for row j into L1 buffer
        compute_yflux_row(dom, f, j + 1, fy_curr_r, fy_curr_ru, fy_curr_rv, fy_curr_e);

        // 3) Fused update of fluid cells in row j directly from L1 buffers
        int i_end = (jg < dom.step_j_glob) ? std::min(NG + dom.nx_loc, i_step_loc) : (NG + dom.nx_loc);
        if (stage == 0) {
            #pragma omp simd
            for (int i = NG; i < i_end; ++i) {
                int id = row + i;
                rho[id]  = rho0[id]  - dtdx * (fx_r[i + 1]  - fx_r[i])  - dtdy * (fy_curr_r[i]  - fy_prev_r[i]);
                rhou[id] = rhou0[id] - dtdx * (fx_ru[i + 1] - fx_ru[i]) - dtdy * (fy_curr_ru[i] - fy_prev_ru[i]);
                rhov[id] = rhov0[id] - dtdx * (fx_rv[i + 1] - fx_rv[i]) - dtdy * (fy_curr_rv[i] - fy_prev_rv[i]);
                E[id]    = E0[id]    - dtdx * (fx_e[i + 1]  - fx_e[i])  - dtdy * (fy_curr_e[i]  - fy_prev_e[i]);
            }
        } else {
            #pragma omp simd
            for (int i = NG; i < i_end; ++i) {
                int id = row + i;
                double nr  = rho[id]  - dtdx * (fx_r[i + 1]  - fx_r[i])  - dtdy * (fy_curr_r[i]  - fy_prev_r[i]);
                double nru = rhou[id] - dtdx * (fx_ru[i + 1] - fx_ru[i]) - dtdy * (fy_curr_ru[i] - fy_prev_ru[i]);
                double nrv = rhov[id] - dtdx * (fx_rv[i + 1] - fx_rv[i]) - dtdy * (fy_curr_rv[i] - fy_prev_rv[i]);
                double ne  = E[id]    - dtdx * (fx_e[i + 1]  - fx_e[i])  - dtdy * (fy_curr_e[i]  - fy_prev_e[i]);
                rho[id]  = 0.5 * rho0[id]  + 0.5 * nr;
                rhou[id] = 0.5 * rhou0[id] + 0.5 * nru;
                rhov[id] = 0.5 * rhov0[id] + 0.5 * nrv;
                E[id]    = 0.5 * E0[id]    + 0.5 * ne;
            }
        }

        std::swap(fy_prev_r,  fy_curr_r);
        std::swap(fy_prev_ru, fy_curr_ru);
        std::swap(fy_prev_rv, fy_curr_rv);
        std::swap(fy_prev_e,  fy_curr_e);
    }
}

__attribute__((noinline))
double compute_dt_and_barrier(const CartDomain& dom, const SoASimdFields& f, double cfl, double& allreduce_s) {
    const int s = f.stride;
    const double inv_dx = 1.0 / dom.dx;
    const double inv_dy = 1.0 / dom.dy;
    const double* __restrict__ rho  = f.rho.data();
    const double* __restrict__ rhou = f.rhou.data();
    const double* __restrict__ rhov = f.rhov.data();
    const double* __restrict__ E    = f.E.data();

    const int i_step_loc = NG + (dom.step_i_glob - dom.i0);
    double dt_loc = 1e30;
    double mass_loc = 0.0;

    for (int j = NG; j < NG + dom.ny_loc; ++j) {
        int row = j * s;
        int jg = dom.j0 + (j - NG);
        int i_end = (jg < dom.step_j_glob) ? std::min(NG + dom.nx_loc, i_step_loc) : (NG + dom.nx_loc);
        #pragma omp simd reduction(min:dt_loc) reduction(+:mass_loc)
        for (int i = NG; i < i_end; ++i) {
            int id = row + i;
            double r = rho[id];
            double inv_r = 1.0 / r;
            double u = rhou[id] * inv_r;
            double v = rhov[id] * inv_r;
            double p = std::fmax(1e-12, GM1 * (E[id] - 0.5 * r * (u * u + v * v)));
            double cs = std::sqrt(GAMMA * p * inv_r);
            double rate = (std::fabs(u) + cs) * inv_dx + (std::fabs(v) + cs) * inv_dy;
            dt_loc = std::fmin(dt_loc, cfl / rate);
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
    cfg.version = "v2_avx512_simd";
    parse_args(argc, argv, cfg);

    CartDomain dom = init_cart_domain(MPI_COMM_WORLD, cfg);
    SoASimdFields f;
    f.allocate(dom);

    const int s = f.stride;
    for (int j = 0; j < dom.ny_tot; ++j) {
        int row = j * s;
        for (int i = 0; i < dom.nx_tot; ++i) {
            int id = row + i;
            if (dom.is_solid_local(i, j)) {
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
            fused_flux_update(dom, f, dt, stage);
            double t3 = MPI_Wtime();

            tm.halo_s  += (t1 - t0);
            tm.recon_s += (t2 - t1);
            tm.flux_s  += (t3 - t2);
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
