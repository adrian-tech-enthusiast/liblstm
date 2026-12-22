#ifndef LSTM_CELL_COMPUTE_H
#define LSTM_CELL_COMPUTE_H

#include "../include/lstm.h"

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

/**
 * Compute the gradient for the the Wy matrix.
 *
 * Gradient formula:
 * dWy = (Ŷt - Yt) * HSt;
 *
 * @param struct lstm_cell_timestamp *timestamp
 *   The current cell timestamp.
 * @param struct vector *expected_output
 *   The expected output of the given timestamp.
 *
 * @return struct matrix*
 *   The gradient of the Wy; otherwise NULL.
 */
struct matrix *lstm_cell_compute_gradient_wy(struct lstm_cell_timestamp *timestamp, struct vector *expected_output);

/**
 * Compute the gradient for the the By vector.
 *
 * Gradient formula:
 * dBy = (Ŷt - Yt) * 1;
 *
 * @param struct lstm_cell_timestamp *timestamp
 *   The current cell timestamp.
 * @param struct vector *expected_output
 *   The expected output of the given timestamp.
 *
 * @return struct vector*
 *   The gradient of the By; otherwise NULL.
 */
struct vector *lstm_cell_compute_gradient_by(struct lstm_cell_timestamp *timestamp, struct vector *expected_output);

/**
 * Compute the gradient for the the Wo matrix.
 *
 * Gradient formula:
 * dWo = (Ŷt - Yt) * Wy * tanh(CSt) * Ot(1 - Ot) * Xt;
 *
 * @param struct lstm_cell_timestamp *timestamp
 *   The current cell timestamp.
 * @param struct lstm_cell_trainable_params *params
 *   The trainable params.
 * @param struct vector *expected_output
 *   The expected output of the given timestamp.
 *
 * @return struct matrix*
 *   The gradient of the Wo; otherwise NULL.
 */
struct matrix *lstm_cell_compute_gradient_wo(struct lstm_cell_timestamp *timestamp, struct lstm_cell_trainable_params *params, struct vector *expected_output);

/**
 * Compute the gradient for the the Bo vector.
 *
 * Gradient formula:
 * dBo = (Ŷt - Yt) * Wy * tanh(CSt) * Ot(1 - Ot) * 1;
 *
 * @param struct lstm_cell_timestamp *timestamp
 *   The current cell timestamp.
 * @param struct lstm_cell_trainable_params *params
 *   The trainable params.
 * @param struct vector *expected_output
 *   The expected output of the given timestamp.
 *
 * @return struct vector*
 *   The gradient of the Bo; otherwise NULL.
 */
struct vector *lstm_cell_compute_gradient_bo(struct lstm_cell_timestamp *timestamp, struct lstm_cell_trainable_params *params, struct vector *expected_output);

/**
 * Compute the gradient for the the Wf matrix.
 *
 * Gradient formula:
 * dWf = (Ŷt - Yt) * Wy * Ot * (1 - tanh²(CSt)) * CSt-1 * Ft(1 - Ft) * Xt;
 *
 * @param struct lstm_cell_timestamp *timestamp
 *   The current cell timestamp.
 * @param struct lstm_cell_trainable_params *params
 *   The trainable params.
 * @param struct vector *expected_output
 *   The expected output of the given timestamp.
 *
 * @return struct matrix*
 *   The gradient of the Wf; otherwise NULL.
 */
struct matrix *lstm_cell_compute_gradient_wf(struct lstm_cell_timestamp *timestamp, struct lstm_cell_trainable_params *params, struct vector *expected_output);

/**
 * Compute the gradient for the the Bf vector.
 *
 * Gradient formula:
 * dBf = (Ŷt - Yt) * Wy * Ot * (1 - tanh²(CSt)) * CSt-1 * Ft(1 - Ft) * 1;
 *
 * @param struct lstm_cell_timestamp *timestamp
 *   The current cell timestamp.
 * @param struct lstm_cell_trainable_params *params
 *   The trainable params.
 * @param struct vector *expected_output
 *   The expected output of the given timestamp.
 *
 * @return struct vector*
 *   The gradient of the Bf; otherwise NULL.
 */
struct vector *lstm_cell_compute_gradient_bf(struct lstm_cell_timestamp *timestamp, struct lstm_cell_trainable_params *params, struct vector *expected_output);

/**
 * Compute the gradient for the the Wi matrix.
 *
 * Gradient formula:
 * dWi = (Ŷt - Yt) * Wy * Ot * (1 - tanh²(CSt)) * Ct * It(1 - It) * Xt;
 *
 * @param struct lstm_cell_timestamp *timestamp
 *   The current cell timestamp.
 * @param struct lstm_cell_trainable_params *params
 *   The trainable params.
 * @param struct vector *expected_output
 *   The expected output of the given timestamp.
 *
 * @return struct matrix*
 *   The gradient of the Wi; otherwise NULL.
 */
struct matrix *lstm_cell_compute_gradient_wi(struct lstm_cell_timestamp *timestamp, struct lstm_cell_trainable_params *params, struct vector *expected_output);

/**
 * Compute the gradient for the the Bi vector.
 *
 * Gradient formula:
 * dBi = (Ŷt - Yt) * Wy * Ot * (1 - tanh²(CSt)) * Ct * It(1 - It) * 1;
 *
 * @param struct lstm_cell_timestamp *timestamp
 *   The current cell timestamp.
 * @param struct lstm_cell_trainable_params *params
 *   The trainable params.
 * @param struct vector *expected_output
 *   The expected output of the given timestamp.
 *
 * @return struct vector*
 *   The gradient of the Bi; otherwise NULL.
 */
struct vector *lstm_cell_compute_gradient_bi(struct lstm_cell_timestamp *timestamp, struct lstm_cell_trainable_params *params, struct vector *expected_output);

/**
 * Compute the gradient for the the Wc matrix.
 *
 * Gradient formula:
 * dWc = (Ŷt - Yt) * Wy * Ot * (1 - tanh²(CSt)) * It * (1 - tanh²(Ct)) * Xt;
 *
 * @param struct lstm_cell_timestamp *timestamp
 *   The current cell timestamp.
 * @param struct lstm_cell_trainable_params *params
 *   The trainable params.
 * @param struct vector *expected_output
 *   The expected output of the given timestamp.
 *
 * @return struct matrix*
 *   The gradient of the Wc; otherwise NULL.
 */
struct matrix *lstm_cell_compute_gradient_wc(struct lstm_cell_timestamp *timestamp, struct lstm_cell_trainable_params *params, struct vector *expected_output);

/**
 * Compute the gradient for the the Bc vector.
 *
 * Gradient formula:
 * dBc = (Ŷt - Yt) * Wy * Ot * (1 - tanh²(CSt)) * It * (1 - tanh²(Ct)) * 1;
 *
 * @param struct lstm_cell_timestamp *timestamp
 *   The current cell timestamp.
 * @param struct lstm_cell_trainable_params *params
 *   The trainable params.
 * @param struct vector *expected_output
 *   The expected output of the given timestamp.
 *
 * @return struct vector*
 *   The gradient of the Bc; otherwise NULL.
 */
struct vector *lstm_cell_compute_gradient_bc(struct lstm_cell_timestamp *timestamp, struct lstm_cell_trainable_params *params, struct vector *expected_output);

#endif // LSTM_CELL_COMPUTE_H
