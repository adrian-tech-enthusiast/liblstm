
#include <stdlib.h>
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
  if (vector_walk(f, activation) == 0) {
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
void lstm_cell_init_values(struct LSTMCell *cell, const long double default_value) {
  int matrix_rows = cell->w_f->rows;
  int matrix_columns = cell->w_f->columns;
  int vector_capacity = cell->b_f->capacity;
  for (size_t i = 0; i < vector_capacity; i++) {
    vector_setl(cell->b_f, i, default_value);
    vector_setl(cell->b_i, i, default_value);
    vector_setl(cell->b_c, i, default_value);
    vector_setl(cell->b_o, i, default_value);
  }
  for (size_t j = 0; j < matrix_rows; j++) {
    for (size_t k = 0; k < matrix_columns; k++) {
      matrix_setl(cell->w_f, j, k, default_value);
      matrix_setl(cell->w_i, j, k, default_value);
      matrix_setl(cell->w_c, j, k, default_value);
      matrix_setl(cell->w_o, j, k, default_value);
    }
  }
}
