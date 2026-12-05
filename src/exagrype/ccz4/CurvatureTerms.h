// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

/**
 * @file
 *
 * Curvature terms which several CCZ4 kernels share
 *
 * The conformal Ricci tensor enters the CCZ4 equations and, once the scalar
 * field of the scalar-tensor theory is a solver of its own, the equation of
 * its K_Phi as well. The routines below hold each formula once, and all
 * kernels call them.
 *
 * Unlike the convention that headers only declare, the routines are
 * implemented here and forced inline, so a kernel which calls them performs
 * the same operations as one which spells them out. Without the attribute,
 * clang calls riccihatNonConservativePart() out of line, and the
 * non-conservative products become 10 to 15 % slower (Apple clang 14, arm64).
 * Unlike tarch's InlineMethod, the attribute does not depend on
 * UseManualInlining. It precedes the declaration, where GCC accepts it, too
 * (src/exagrype/ccz4/adrs/0009-the-kernels-do-few-operations.md).
 *
 * The kernels evolve phi itself, with the non-logarithmic gradients
 * P_i = d_i phi and A_i = d_i alpha
 * (src/exagrype/ccz4/adrs/0008-the-kernels-evolve-phi.md).
 */

namespace exagrype {
  namespace ccz4 {
    /**
     * Contraction S^ij M_ij of two symmetric matrices
     *
     * With the inverse conformal metric as S, this is the trace of M.
     *
     * @param S Symmetric matrix. Only the upper triangle is read.
     * @param M Symmetric matrix. Only the upper triangle is read.
     */
    __attribute__((always_inline)) inline double contractSymmetricMatrices(
      const double S[3][3],
      const double M[3][3]
    ) {
      return S[0][0] * M[0][0]
           + S[1][1] * M[1][1]
           + S[2][2] * M[2][2]
           + 2.0 * ( S[0][1] * M[0][1]
                   + S[0][2] * M[0][2]
                   + S[1][2] * M[1][2] );
    }

    /**
     * Christoffel symbols of the conformal metric
     *
     * @param DD
     *   DD[k][i][j] = D_kij, i.e. half the derivative of the conformal metric
     *   g_ij along k.
     * @param g_contr
     *   Inverse conformal metric.
     * @param Christoffel_tilde_down
     *   Christoffel_tilde_down[k][i][j] = Gamma_kij = D_ijk + D_jik - D_kij,
     *   the first kind, with the lowered index first.
     * @param Christoffel_tilde
     *   Christoffel_tilde[i][j][k] = Gamma^k_ij = g^kl Gamma_lij.
     */
    __attribute__((always_inline)) inline void christoffelSymbols(
      const double DD[3][3][3],
      const double g_contr[3][3],
      double       Christoffel_tilde_down[3][3][3],
      double       Christoffel_tilde[3][3][3]
    ) {
      for (int i = 0; i < 3; i++)
      for (int j = i; j < 3; j++) {
        for (int k = 0; k < 3; k++) {
          Christoffel_tilde_down[k][i][j]
            = DD[i][j][k] + DD[j][i][k] - DD[k][i][j];
          Christoffel_tilde_down[k][j][i] = Christoffel_tilde_down[k][i][j];
        }
        for (int k = 0; k < 3; k++) {
          double temp = 0;
          for (int l = 0; l < 3; l++)
            temp += g_contr[k][l] * Christoffel_tilde_down[l][i][j];
          Christoffel_tilde[i][j][k] = temp;
          Christoffel_tilde[j][i][k] = temp;
        }
      }
    }

    /**
     * Contracted Christoffel symbols Gtilde^i = g^jk Gamma^i_jk
     *
     * @param g_contr           Inverse conformal metric.
     * @param Christoffel_tilde Christoffel_tilde[i][j][k] = Gamma^k_ij.
     * @param Gtilde            Result.
     */
    __attribute__((always_inline)) inline void contractedChristoffelSymbols(
      const double g_contr[3][3],
      const double Christoffel_tilde[3][3][3],
      double       Gtilde[3]
    ) {
      for (int i = 0; i < 3; i++) {
        Gtilde[i] = g_contr[0][0] * Christoffel_tilde[0][0][i]
                  + g_contr[1][1] * Christoffel_tilde[1][1][i]
                  + g_contr[2][2] * Christoffel_tilde[2][2][i]
                  + 2.0 * ( g_contr[0][1] * Christoffel_tilde[0][1][i]
                          + g_contr[0][2] * Christoffel_tilde[0][2][i]
                          + g_contr[1][2] * Christoffel_tilde[1][2][i] );
      }
    }

    /**
     * Part of Riccihat, the conformal Ricci tensor with the Z4 terms, which
     * holds no derivatives of the evolved quantities
     *
     * This is the share of the source. The products of two Christoffel
     * symbols dominate its cost. With the last index raised,
     * X[a][b][c] = g^cm Gamma_abm, each of their three sums over k, l, m
     * collapses to a sum of nine terms: about 400 instead of 1134 floating
     * point operations, at the price of rounding differences.
     *
     * Riccihat replaces the contracted Christoffel symbols Gtilde by Ghat,
     * which brings in the Z4 terms, i.e. the terms with Ghat and
     * DeltaGamma = Ghat - Gtilde. The scalar-tensor theory scales them by
     * 1/F: it hands in other vectors for Ghat and DeltaGamma.
     *
     * @param g_cov                  Conformal metric.
     * @param g_contr                Inverse conformal metric.
     * @param DD                     DD[k][i][j] = D_kij.
     * @param PP                     PP[k] = P_k = d_k phi.
     * @param Christoffel_tilde      Christoffel_tilde[i][j][k] = Gamma^k_ij.
     * @param Christoffel_tilde_down Christoffel_tilde_down[k][i][j]=Gamma_kij.
     * @param Ghat                   Ghat^k.
     * @param DeltaGamma             Ghat^k - Gtilde^k.
     * @param PPdotPP                g^ij P_i P_j.
     * @param PPdotGtilde            P_k Gtilde^k.
     * @param invPhi                 1/phi.
     * @param Riccihat               Result, a symmetric matrix.
     */
    __attribute__((always_inline)) inline void riccihatSourcePart(
      const double g_cov[3][3],
      const double g_contr[3][3],
      const double DD[3][3][3],
      const double PP[3],
      const double Christoffel_tilde[3][3][3],
      const double Christoffel_tilde_down[3][3][3],
      const double Ghat[3],
      const double DeltaGamma[3],
      const double PPdotPP,
      const double PPdotGtilde,
      const double invPhi,
      double       Riccihat[3][3]
    ) {
      double X[3][3][3];
      for (int a = 0; a < 3; a++)
      for (int b = 0; b < 3; b++)
      for (int c = 0; c < 3; c++) {
        double temp = 0;
        for (int m = 0; m < 3; m++)
          temp += g_contr[c][m] * Christoffel_tilde_down[a][b][m];
        X[a][b][c] = temp;
      }
      // T[i][j] = sum_kl Gamma^k_li X[j][k][l]: the sums with
      // Gamma^k_li Gamma_jkm and Gamma^k_lj Gamma_ikm are T[i][j] and T[j][i]
      double T[3][3];
      for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++) {
        double temp = 0;
        for (int k = 0; k < 3; k++)
        for (int l = 0; l < 3; l++)
          temp += Christoffel_tilde[l][i][k] * X[j][k][l];
        T[i][j] = temp;
      }

      // (g DeltaGamma)_i: the terms with DeltaGamma and P are
      // (g DeltaGamma)_i P_j + (g DeltaGamma)_j P_i - g_ij P.DeltaGamma
      double gDeltaGamma[3];
      for (int i = 0; i < 3; i++)
        gDeltaGamma[i] = g_cov[i][0] * DeltaGamma[0]
                       + g_cov[i][1] * DeltaGamma[1]
                       + g_cov[i][2] * DeltaGamma[2];
      const double PPdotDeltaGamma = PP[0] * DeltaGamma[0]
                                   + PP[1] * DeltaGamma[1]
                                   + PP[2] * DeltaGamma[2];
      const double factor = -2.0 * invPhi * invPhi * PPdotPP
                          - invPhi * PPdotGtilde;

      for (int i = 0; i < 3; i++)
      for (int j = i; j < 3; j++) {
        double temp1 = 0, temp2 = 0, temp4 = T[i][j] + T[j][i];
        for (int k = 0; k < 3; k++) {
          temp1 += Ghat[k] * DD[k][i][j];
          temp2 += PP[k] * Christoffel_tilde[i][j][k];
          for (int m = 0; m < 3; m++)
            temp4 += Christoffel_tilde[i][m][k] * X[k][j][m];
        }
        const double temp3 = gDeltaGamma[i] * PP[j] + gDeltaGamma[j] * PP[i]
                           - g_cov[i][j] * PPdotDeltaGamma;
        Riccihat[i][j] = temp1 - invPhi * temp2 + invPhi * temp3 + temp4
                       + factor * g_cov[i][j];
        Riccihat[j][i] = Riccihat[i][j];
      }
    }

    /**
     * Part of Riccihat, the conformal Ricci tensor with the Z4 terms, which
     * is linear in the derivatives of the evolved quantities
     *
     * This is the share of the non-conservative product. Riccihat replaces
     * the contracted Christoffel symbols by Ghat, so its derivative brings in
     * the Z4 terms. The scalar-tensor theory scales these by 1/F: it hands in
     * another field instead of the derivative of Ghat.
     *
     * @param g_cov    Conformal metric.
     * @param g_contr  Inverse conformal metric.
     * @param dGhat    dGhat[k][i] is the derivative of Ghat^i along k.
     * @param dDD      dDD[k][l][i][j] is the derivative of D_lij along k.
     * @param dPP      dPP[k][i] is the derivative of P_i along k.
     * @param invPhi   1/phi.
     * @param Riccihat Result, a symmetric matrix.
     */
    __attribute__((always_inline)) inline void riccihatNonConservativePart(
      const double g_cov[3][3],
      const double g_contr[3][3],
      const double dGhat[3][3],
      const double dDD[3][3][3][3],
      const double dPP[3][3],
      const double invPhi,
      double       Riccihat[3][3]
    ) {
      const double trdPP = g_contr[0][0] * dPP[0][0]
                         + g_contr[1][1] * dPP[1][1]
                         + g_contr[2][2] * dPP[2][2]
                         + g_contr[0][1] * (dPP[0][1] + dPP[1][0])
                         + g_contr[0][2] * (dPP[0][2] + dPP[2][0])
                         + g_contr[1][2] * (dPP[1][2] + dPP[2][1]);
      for (int i = 0; i < 3; i++)
      for (int j = i; j < 3; j++) {
        const double temp1
          = g_cov[0][i] * dGhat[j][0] + g_cov[0][j] * dGhat[i][0]
          + g_cov[1][i] * dGhat[j][1] + g_cov[1][j] * dGhat[i][1]
          + g_cov[2][i] * dGhat[j][2] + g_cov[2][j] * dGhat[i][2];
        const double temp2
          = g_contr[0][0] * dDD[0][0][i][j]
          + g_contr[1][1] * dDD[1][1][i][j]
          + g_contr[2][2] * dDD[2][2][i][j]
          + g_contr[0][1] * (dDD[0][1][i][j] + dDD[1][0][i][j])
          + g_contr[0][2] * (dDD[0][2][i][j] + dDD[2][0][i][j])
          + g_contr[1][2] * (dDD[1][2][i][j] + dDD[2][1][i][j]);
        Riccihat[i][j] = 0.5 * invPhi * (dPP[i][j] + dPP[j][i])
                       + 0.5 * temp1 - temp2
                       + invPhi * g_cov[i][j] * trdPP;
        Riccihat[j][i] = Riccihat[i][j];
      }
    }
  } // namespace ccz4
} // namespace exagrype
