
#include <stdlib.h>
#include <activation.h>
#include "lstm_cell_compute.h"

/**
 * {@inheritdoc}
 */
struct vector *lstm_cell_compute_gate(struct matrix *w, struct vector *x, struct vector *b, long double (*activation)(long double)) {
  struct vector *mul = matrix_mul_vector(w, x);
  if (mul == NULL) {
    return NULL;
  }
  struct vector *f = vector_add(mul, b);
  if (f == NULL) {
    vector_destroy(mul);
    return NULL;
  }
  // Apply the activation function.
  if (activation != NULL && vector_walk(f, activation) == 0) {
    vector_destroy(mul);
    return NULL;
  }
  // Realse memory related with temporary vars.
  vector_destroy(mul);
  // Return the result.
  return f;
}

/**
 * {@inheritdoc}
 */
struct vector *lstm_cell_compute_cell_state(struct vector *f, struct vector *c_prev, struct vector *i, struct vector *c) {
  struct vector *a = vector_hadamard_product(f, c_prev);
  if (a == NULL) {
    return NULL;
  }
  struct vector *b = vector_hadamard_product(i, c);
  if (b == NULL) {
    vector_destroy(a);
    return NULL;
  }
  struct vector *c_next = vector_add(a, b);
  if (c_next == NULL) {
    vector_destroy(a);
    vector_destroy(b);
    return NULL;
  }
  // Realse memory related with temporary vars.
  vector_destroy(a);
  vector_destroy(b);
  // Return the updated cell state.
  return c_next;
}

/**
 * {@inheritdoc}
 */
struct vector *lstm_cell_compute_hidden_state(struct vector *o, struct vector *c_next, long double (*activation)(long double)) {
  struct vector *a = vector_clone(c_next);
  if (a == NULL) {
    return NULL;
  }
  if (vector_walk(a, activation) == 0) {
    vector_destroy(a);
    return NULL;
  }
  struct vector *h_next = vector_hadamard_product(o, a);
  if (h_next == NULL) {
    vector_destroy(a);
    return NULL;
  }
  // Realse memory related with temporary vars.
  vector_destroy(a);
  // Return the updated hidden state.
  return h_next;
}

/**
 * {@inheritdoc}
 */
struct matrix *lstm_cell_compute_gradient_wy(struct lstm_cell_timestamp *timestamp, struct vector *expected_output) {
  // 1. Calculate: (ŷ - y).
  struct vector *error_v = vector_sub(timestamp->output, expected_output);
  struct matrix *error_m = vector_to_matrix(error_v);
  // 2. Calculate: dWy = (Ŷt - Yt) * HSt.
  struct matrix *out_h = vector_to_matrix(timestamp->out_h);
  struct matrix *transpose_out_h = matrix_transpose(out_h);
  // 3. Store result.
  struct matrix *gradient_wy = matrix_mul(error_m, transpose_out_h);
  // 4. Clear temporary variables.
  vector_destroy(error_v);
  matrix_destroy(error_m);
  matrix_destroy(out_h);
  matrix_destroy(transpose_out_h);
  // 5. Return the result.
  return gradient_wy;
}

/**
 * {@inheritdoc}
 */
struct vector *lstm_cell_compute_gradient_by(struct lstm_cell_timestamp *timestamp, struct vector *expected_output) {
  // 1. Calculate: (ŷ - y) * 1.
  return vector_sub(timestamp->output, expected_output);
}

/**
 * {@inheritdoc}
 */
struct matrix *lstm_cell_compute_gradient_wo(struct lstm_cell_timestamp *timestamp, struct lstm_cell_trainable_params *params, struct vector *expected_output) {
  // 1. Calculate: (ŷ - y).
  struct vector *error_v = vector_sub(timestamp->output, expected_output);
  struct matrix *error_m = vector_to_matrix(error_v);
  struct matrix *transpose_error = matrix_transpose(error_m);
  // 2. Calculate: (Ŷt - Yt) * Wy.
  struct matrix *a = matrix_mul(transpose_error, params->w_y);
  struct matrix *transpose_a = matrix_transpose(a);
  struct vector *b = matrix_to_vector(transpose_a);
  // 3. Calculate: (Ŷt - Yt) * Wy * tanh(CSt).
  struct vector *cst = vector_clone(timestamp->out_c);
  vector_walk(cst, &itanhl);
  struct vector *c = vector_hadamard_product(b, cst);
  // 4. Calculate: Ot(1 - Ot).
  struct vector *d = vector_clone(timestamp->cache_o);
  struct vector *e = vector_scalar_sub(1, d);
  struct vector *f = vector_hadamard_product(d, e);
  // 5. Calculate: (Ŷt - Yt) * Wy * tanh(CSt) * Ot(1 - Ot).
  struct vector *g = vector_hadamard_product(c, f);
  struct matrix *h = vector_to_matrix(g);
  // 6. Calculate: Xt.
  struct vector *xt = vector_clone(timestamp->cache_x);
  struct matrix *i = vector_to_matrix(xt);
  struct matrix *j = matrix_transpose(i);
  // 7. Calculate: (Ŷt - Yt) * Wy * tanh(CSt) * Ot(1 - Ot) * Xt.
  struct matrix *gradient_wo = matrix_mul(h, j);
  // 8. Clear temporary variables.
  vector_destroy(error_v);
  matrix_destroy(error_m);
  matrix_destroy(transpose_error);
  matrix_destroy(a);
  matrix_destroy(transpose_a);
  vector_destroy(b);
  vector_destroy(cst);
  vector_destroy(c);
  vector_destroy(d);
  vector_destroy(e);
  vector_destroy(f);
  vector_destroy(g);
  matrix_destroy(h);
  vector_destroy(xt);
  matrix_destroy(i);
  matrix_destroy(j);
  // 9. Return the result.
  return gradient_wo;
}

/**
 * {@inheritdoc}
 */
struct vector *lstm_cell_compute_gradient_bo(struct lstm_cell_timestamp *timestamp, struct lstm_cell_trainable_params *params, struct vector *expected_output) {
  // 1. Calculate: (ŷ - y).
  struct vector *error_v = vector_sub(timestamp->output, expected_output);
  struct matrix *error_m = vector_to_matrix(error_v);
  struct matrix *transpose_error = matrix_transpose(error_m);
  // 2. Calculate: (Ŷt - Yt) * Wy.
  struct matrix *a = matrix_mul(transpose_error, params->w_y);
  struct matrix *transpose_a = matrix_transpose(a);
  struct vector *b = matrix_to_vector(transpose_a);
  // 3. Calculate: (Ŷt - Yt) * Wy * tanh(CSt).
  struct vector *cst = vector_clone(timestamp->out_c);
  vector_walk(cst, &itanhl);
  struct vector *c = vector_hadamard_product(b, cst);
  // 4. Calculate: Ot(1 - Ot).
  struct vector *d = vector_clone(timestamp->cache_o);
  struct vector *e = vector_scalar_sub(1, d);
  struct vector *f = vector_hadamard_product(d, e);
  // 5. Calculate: (Ŷt - Yt) * Wy * tanh(CSt) * Ot(1 - Ot) * 1.
  struct vector *gradient_bo = vector_hadamard_product(c, f);
  // 8. Clear temporary variables.
  vector_destroy(error_v);
  matrix_destroy(error_m);
  matrix_destroy(transpose_error);
  matrix_destroy(a);
  matrix_destroy(transpose_a);
  vector_destroy(b);
  vector_destroy(cst);
  vector_destroy(c);
  vector_destroy(d);
  vector_destroy(e);
  vector_destroy(f);
  // 9. Return the result.
  return gradient_bo;
}

/**
 * {@inheritdoc}
 */
struct matrix *lstm_cell_compute_gradient_wf(struct lstm_cell_timestamp *timestamp, struct lstm_cell_trainable_params *params, struct vector *expected_output) {
  // 1. Calculate: (ŷ - y).
  struct vector *error_v = vector_sub(timestamp->output, expected_output);
  struct matrix *error_m = vector_to_matrix(error_v);
  struct matrix *transpose_error = matrix_transpose(error_m);
  // 2. Calculate: (Ŷt - Yt) * Wy.
  struct matrix *a = matrix_mul(transpose_error, params->w_y);
  struct matrix *transpose_a = matrix_transpose(a);
  struct vector *b = matrix_to_vector(transpose_a);
  // 3. Calculate: (Ŷt - Yt) * Wy * Ot.
  struct vector *ot = vector_clone(timestamp->cache_o);
  struct vector *c = vector_hadamard_product(b, ot);
  // 4. Calculate: 1 - tanh²(CSt).
  struct vector *cst = vector_clone(timestamp->out_c);
  vector_walk(cst, &itanhl_derivative);
  // 5. Calculate: (Ŷt - Yt) * Wy * Ot * (1 - tanh²(CSt)).
  struct vector *d = vector_hadamard_product(c, cst);
  // 6. Calculate: (Ŷt - Yt) * Wy * Ot * (1 - tanh²(CSt)) * CSt-1.
  struct vector *e = vector_clone(timestamp->in_c);
  struct vector *f = vector_hadamard_product(d, e);
  // 7. Calculate: Ft(1 - Ft).
  struct vector *g = vector_clone(timestamp->cache_f);
  struct vector *h = vector_scalar_sub(1, g);
  struct vector *i = vector_hadamard_product(g, h);
  // 8. Calculate: (Ŷt - Yt) * Wy * Ot * (1 - tanh²(CSt)) * CSt-1 * Ft(1 - Ft).
  struct vector *j = vector_hadamard_product(f, i);
  struct matrix *k = vector_to_matrix(j);
  // 9. Calculate: Xt.
  struct vector *xt = vector_clone(timestamp->cache_x);
  struct matrix *l = vector_to_matrix(xt);
  struct matrix *m = matrix_transpose(l);
  // 10. Calculate: (Ŷt - Yt) * Wy * Ot * (1 - tanh²(CSt)) * CSt-1 * Ft(1 - Ft) * Xt;
  struct matrix *gradient_wf = matrix_mul(k, m);
  // 11. Clear temporary variables.
  vector_destroy(error_v);
  matrix_destroy(error_m);
  matrix_destroy(transpose_error);
  matrix_destroy(a);
  matrix_destroy(transpose_a);
  vector_destroy(b);
  vector_destroy(ot);
  vector_destroy(c);
  vector_destroy(cst);
  vector_destroy(d);
  vector_destroy(e);
  vector_destroy(f);
  vector_destroy(g);
  vector_destroy(h);
  vector_destroy(i);
  vector_destroy(j);
  matrix_destroy(k);
  vector_destroy(xt);
  matrix_destroy(l);
  matrix_destroy(m);
  // 12. Return the result.
  return gradient_wf;
}

/**
 * {@inheritdoc}
 */
struct vector *lstm_cell_compute_gradient_bf(struct lstm_cell_timestamp *timestamp, struct lstm_cell_trainable_params *params, struct vector *expected_output) {
  // 1. Calculate: (ŷ - y).
  struct vector *error_v = vector_sub(timestamp->output, expected_output);
  struct matrix *error_m = vector_to_matrix(error_v);
  struct matrix *transpose_error = matrix_transpose(error_m);
  // 2. Calculate: (Ŷt - Yt) * Wy.
  struct matrix *a = matrix_mul(transpose_error, params->w_y);
  struct matrix *transpose_a = matrix_transpose(a);
  struct vector *b = matrix_to_vector(transpose_a);
  // 3. Calculate: (Ŷt - Yt) * Wy * Ot.
  struct vector *ot = vector_clone(timestamp->cache_o);
  struct vector *c = vector_hadamard_product(b, ot);
  // 4. Calculate: 1 - tanh²(CSt).
  struct vector *cst = vector_clone(timestamp->out_c);
  vector_walk(cst, &itanhl_derivative);
  // 5. Calculate: (Ŷt - Yt) * Wy * Ot * (1 - tanh²(CSt)).
  struct vector *d = vector_hadamard_product(c, cst);
  // 6. Calculate: (Ŷt - Yt) * Wy * Ot * (1 - tanh²(CSt)) * CSt-1.
  struct vector *e = vector_clone(timestamp->in_c);
  struct vector *f = vector_hadamard_product(d, e);
  // 7. Calculate: Ft(1 - Ft).
  struct vector *g = vector_clone(timestamp->cache_f);
  struct vector *h = vector_scalar_sub(1, g);
  struct vector *i = vector_hadamard_product(g, h);
  // 8. Calculate: (Ŷt - Yt) * Wy * Ot * (1 - tanh²(CSt)) * CSt-1 * Ft(1 - Ft) * 1;
  struct vector *gradient_bf = vector_hadamard_product(f, i);
  // 9. Clear temporary variables.
  vector_destroy(error_v);
  matrix_destroy(error_m);
  matrix_destroy(transpose_error);
  matrix_destroy(a);
  matrix_destroy(transpose_a);
  vector_destroy(b);
  vector_destroy(ot);
  vector_destroy(c);
  vector_destroy(cst);
  vector_destroy(d);
  vector_destroy(e);
  vector_destroy(f);
  vector_destroy(g);
  vector_destroy(h);
  vector_destroy(i);
  // 10. Return the result.
  return gradient_bf;
}

/**
 * {@inheritdoc}
 */
struct matrix *lstm_cell_compute_gradient_wi(struct lstm_cell_timestamp *timestamp, struct lstm_cell_trainable_params *params, struct vector *expected_output) {
  // 1. Calculate: (ŷ - y).
  struct vector *error_v = vector_sub(timestamp->output, expected_output);
  struct matrix *error_m = vector_to_matrix(error_v);
  struct matrix *transpose_error = matrix_transpose(error_m);
  // 2. Calculate: (Ŷt - Yt) * Wy.
  struct matrix *a = matrix_mul(transpose_error, params->w_y);
  struct matrix *transpose_a = matrix_transpose(a);
  struct vector *b = matrix_to_vector(transpose_a);
  // 3. Calculate: (Ŷt - Yt) * Wy * Ot.
  struct vector *ot = vector_clone(timestamp->cache_o);
  struct vector *c = vector_hadamard_product(b, ot);
  // 4. Calculate: 1 - tanh²(CSt).
  struct vector *cst = vector_clone(timestamp->out_c);
  vector_walk(cst, &itanhl_derivative);
  // 5. Calculate: (Ŷt - Yt) * Wy * Ot * (1 - tanh²(CSt)).
  struct vector *d = vector_hadamard_product(c, cst);
  // 6. Calculate: (Ŷt - Yt) * Wy * Ot * (1 - tanh²(CSt)) * Ct.
  struct vector *e = vector_clone(timestamp->cache_c);
  struct vector *f = vector_hadamard_product(d, e);
  // 7. Calculate: It(1 - It).
  struct vector *g = vector_clone(timestamp->cache_i);
  struct vector *h = vector_scalar_sub(1, g);
  struct vector *i = vector_hadamard_product(g, h);
  // 8. Calculate: (Ŷt - Yt) * Wy * Ot * (1 - tanh²(CSt)) * Ct * It(1 - It).
  struct vector *j = vector_hadamard_product(f, i);
  struct matrix *k = vector_to_matrix(j);
  // 9. Calculate: Xt.
  struct vector *xt = vector_clone(timestamp->cache_x);
  struct matrix *l = vector_to_matrix(xt);
  struct matrix *m = matrix_transpose(l);
  // 10. Calculate: (Ŷt - Yt) * Wy * Ot * (1 - tanh²(CSt)) * Ct * It(1 - It) * Xt;
  struct matrix *gradient_wi = matrix_mul(k, m);
  // 11. Clear temporary variables.
  vector_destroy(error_v);
  matrix_destroy(error_m);
  matrix_destroy(transpose_error);
  matrix_destroy(a);
  matrix_destroy(transpose_a);
  vector_destroy(b);
  vector_destroy(ot);
  vector_destroy(c);
  vector_destroy(cst);
  vector_destroy(d);
  vector_destroy(e);
  vector_destroy(f);
  vector_destroy(g);
  vector_destroy(h);
  vector_destroy(i);
  vector_destroy(j);
  matrix_destroy(k);
  vector_destroy(xt);
  matrix_destroy(l);
  matrix_destroy(m);
  // 12. Return the result.
  return gradient_wi;
}

/**
 * {@inheritdoc}
 */
struct vector *lstm_cell_compute_gradient_bi(struct lstm_cell_timestamp *timestamp, struct lstm_cell_trainable_params *params, struct vector *expected_output) {
  // 1. Calculate: (ŷ - y).
  struct vector *error_v = vector_sub(timestamp->output, expected_output);
  struct matrix *error_m = vector_to_matrix(error_v);
  struct matrix *transpose_error = matrix_transpose(error_m);
  // 2. Calculate: (Ŷt - Yt) * Wy.
  struct matrix *a = matrix_mul(transpose_error, params->w_y);
  struct matrix *transpose_a = matrix_transpose(a);
  struct vector *b = matrix_to_vector(transpose_a);
  // 3. Calculate: (Ŷt - Yt) * Wy * Ot.
  struct vector *ot = vector_clone(timestamp->cache_o);
  struct vector *c = vector_hadamard_product(b, ot);
  // 4. Calculate: 1 - tanh²(CSt).
  struct vector *cst = vector_clone(timestamp->out_c);
  vector_walk(cst, &itanhl_derivative);
  // 5. Calculate: (Ŷt - Yt) * Wy * Ot * (1 - tanh²(CSt)).
  struct vector *d = vector_hadamard_product(c, cst);
  // 6. Calculate: (Ŷt - Yt) * Wy * Ot * (1 - tanh²(CSt)) * Ct.
  struct vector *e = vector_clone(timestamp->cache_c);
  struct vector *f = vector_hadamard_product(d, e);
  // 7. Calculate: It(1 - It).
  struct vector *g = vector_clone(timestamp->cache_i);
  struct vector *h = vector_scalar_sub(1, g);
  struct vector *i = vector_hadamard_product(g, h);
  // 8. Calculate: (Ŷt - Yt) * Wy * Ot * (1 - tanh²(CSt)) * Ct * It(1 - It) * 1.
  struct vector *gradient_bi = vector_hadamard_product(f, i);
  // 9. Clear temporary variables.
  vector_destroy(error_v);
  matrix_destroy(error_m);
  matrix_destroy(transpose_error);
  matrix_destroy(a);
  matrix_destroy(transpose_a);
  vector_destroy(b);
  vector_destroy(ot);
  vector_destroy(c);
  vector_destroy(cst);
  vector_destroy(d);
  vector_destroy(e);
  vector_destroy(f);
  vector_destroy(g);
  vector_destroy(h);
  vector_destroy(i);
  // 10. Return the result.
  return gradient_bi;
}

/**
 * {@inheritdoc}
 */
struct matrix *lstm_cell_compute_gradient_wc(struct lstm_cell_timestamp *timestamp, struct lstm_cell_trainable_params *params, struct vector *expected_output) {
  // 1. Calculate: (ŷ - y).
  struct vector *error_v = vector_sub(timestamp->output, expected_output);
  struct matrix *error_m = vector_to_matrix(error_v);
  struct matrix *transpose_error = matrix_transpose(error_m);
  // 2. Calculate: (Ŷt - Yt) * Wy.
  struct matrix *a = matrix_mul(transpose_error, params->w_y);
  struct matrix *transpose_a = matrix_transpose(a);
  struct vector *b = matrix_to_vector(transpose_a);
  // 3. Calculate: (Ŷt - Yt) * Wy * Ot.
  struct vector *ot = vector_clone(timestamp->cache_o);
  struct vector *c = vector_hadamard_product(b, ot);
  // 4. Calculate: 1 - tanh²(CSt).
  struct vector *cst = vector_clone(timestamp->out_c);
  vector_walk(cst, &itanhl_derivative);
  // 5. Calculate: (Ŷt - Yt) * Wy * Ot * (1 - tanh²(CSt)).
  struct vector *d = vector_hadamard_product(c, cst);
  // 6. Calculate: (Ŷt - Yt) * Wy * Ot * (1 - tanh²(CSt)) * It.
  struct vector *e = vector_clone(timestamp->cache_i);
  struct vector *f = vector_hadamard_product(d, e);
  // 7. Calculate: 1 - tanh²(Ct).
  struct vector *ct = vector_clone(timestamp->cache_c);
  vector_walk(ct, &itanhl_derivative);
  // 8. Calculate: (Ŷt - Yt) * Wy * Ot * (1 - tanh²(CSt)) * It * (1 - tanh²(Ct)).
  struct vector *j = vector_hadamard_product(f, ct);
  struct matrix *k = vector_to_matrix(j);
  // 9. Calculate: Xt.
  struct vector *xt = vector_clone(timestamp->cache_x);
  struct matrix *l = vector_to_matrix(xt);
  struct matrix *m = matrix_transpose(l);
  // 10. Calculate: (Ŷt - Yt) * Wy * Ot * (1 - tanh²(CSt)) * It * (1 - tanh²(Ct)) * Xt;
  struct matrix *gradient_wc = matrix_mul(k, m);
  // 11. Clear temporary variables.
  vector_destroy(error_v);
  matrix_destroy(error_m);
  matrix_destroy(transpose_error);
  matrix_destroy(a);
  matrix_destroy(transpose_a);
  vector_destroy(b);
  vector_destroy(ot);
  vector_destroy(c);
  vector_destroy(cst);
  vector_destroy(d);
  vector_destroy(e);
  vector_destroy(f);
  vector_destroy(ct);
  vector_destroy(j);
  matrix_destroy(k);
  vector_destroy(xt);
  matrix_destroy(l);
  matrix_destroy(m);
  // 12. Return the result.
  return gradient_wc;
}

/**
 * {@inheritdoc}
 */
struct vector *lstm_cell_compute_gradient_bc(struct lstm_cell_timestamp *timestamp, struct lstm_cell_trainable_params *params, struct vector *expected_output) {
  // 1. Calculate: (ŷ - y).
  struct vector *error_v = vector_sub(timestamp->output, expected_output);
  struct matrix *error_m = vector_to_matrix(error_v);
  struct matrix *transpose_error = matrix_transpose(error_m);
  // 2. Calculate: (Ŷt - Yt) * Wy.
  struct matrix *a = matrix_mul(transpose_error, params->w_y);
  struct matrix *transpose_a = matrix_transpose(a);
  struct vector *b = matrix_to_vector(transpose_a);
  // 3. Calculate: (Ŷt - Yt) * Wy * Ot.
  struct vector *ot = vector_clone(timestamp->cache_o);
  struct vector *c = vector_hadamard_product(b, ot);
  // 4. Calculate: 1 - tanh²(CSt).
  struct vector *cst = vector_clone(timestamp->out_c);
  vector_walk(cst, &itanhl_derivative);
  // 5. Calculate: (Ŷt - Yt) * Wy * Ot * (1 - tanh²(CSt)).
  struct vector *d = vector_hadamard_product(c, cst);
  // 6. Calculate: (Ŷt - Yt) * Wy * Ot * (1 - tanh²(CSt)) * It.
  struct vector *e = vector_clone(timestamp->cache_i);
  struct vector *f = vector_hadamard_product(d, e);
  // 7. Calculate: 1 - tanh²(Ct).
  struct vector *ct = vector_clone(timestamp->cache_c);
  vector_walk(ct, &itanhl_derivative);
  // 8. Calculate: (Ŷt - Yt) * Wy * Ot * (1 - tanh²(CSt)) * It * (1 - tanh²(Ct)) * 1.
  struct vector *gradient_bc = vector_hadamard_product(f, ct);
  // 9. Clear temporary variables.
  vector_destroy(error_v);
  matrix_destroy(error_m);
  matrix_destroy(transpose_error);
  matrix_destroy(a);
  matrix_destroy(transpose_a);
  vector_destroy(b);
  vector_destroy(ot);
  vector_destroy(c);
  vector_destroy(cst);
  vector_destroy(d);
  vector_destroy(e);
  vector_destroy(f);
  vector_destroy(ct);
  // 10. Return the result.
  return gradient_bc;
}
