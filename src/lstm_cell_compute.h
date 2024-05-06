#ifndef LSTM_CELL_COMPUTE_H
#define LSTM_CELL_COMPUTE_H

#include "../include/lstm.h"

/**
 * Set the given value in all the weight and bias of the given LSTM cell object.
 *
 * @param struct LSTMCell *cell
 *   The LSTM cell object to set weight and bias values.
 * @param const long double default_value
 *   The value to set.
 */
void lstm_cell_init_values(struct LSTMCell *cell, const long double default_value);

/**
 * Compute a gate value with the given input, weights, bias and activation function.
 *
 * Formula: f(x) = activation(w * x + b).
 *
 * @param struct matrix *w
 *   The weights matrix.
 * @param struct vector *x
 *   The input vector.
 * @param struct vector *b
 *   The bias vector.
 * @param long double (*activation)(long double)
 *   The reference to the activation function to call.
 *
 * @return struct vector*
 *   The pointer to the new vector with the result of the gate value, otherwise NULL.
 */
struct vector *lstm_cell_compute_gate(struct matrix *w, struct vector *x, struct vector *b, long double (*activation)(long double));

/**
 * Compute a new cell state value(Cell State Update Mechanism).
 *
 * Formula: c_next = (f * c_prev) + (i * c).
 *
 * @param struct vector *f
 *   The vector with the forget gate value.
 * @param struct vector *c_prev
 *   The vector with the previous cell state value.
 * @param struct vector *i
 *   The vector with the input gate value.
 * @param struct vector *c
 *   The vector with the candidate gate value.
 *
 * @return struct vector*
 *   The pointer to the new vector with the result of the cell state value, otherwise NULL.
 */
struct vector *lstm_cell_compute_cell_state(struct vector *f, struct vector *c_prev, struct vector *i, struct vector *c);

/**
 * Compute a new hidden state value(Hidden State Update Mechanism).
 *
 * Formula: h_next = o * activation(c_next).
 *
 * @param struct vector *o
 *   The vector with the output gate value.
 * @param struct vector *c_next
 *   The vector with the previous cell next value.
 * @param long double (*activation)(long double)
 *   The reference to the activation function to call.
 *
 * @return struct vector*
 *   The pointer to the new vector with the result of the hidden state value, otherwise NULL.
 */
struct vector *lstm_cell_compute_hidden_state(struct vector *o, struct vector *c_next, long double (*activation)(long double));

#endif
