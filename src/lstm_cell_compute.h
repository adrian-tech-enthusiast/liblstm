#ifndef LSTM_CELL_COMPUTE_H
#define LSTM_CELL_COMPUTE_H

#include "../include/lstm.h"

/**
 * What the backward pass keeps from one step to the one before it. The names are those of the formulas
 * at lstm_internal_cell_compute_step_gradients().
 */
struct lstm_cell_workspace {

  /**
   * The gradient of the loss by the hidden state.
   *
   * @var struct vector *d_h.
   */
  struct vector *d_h;

  /**
   * The gradient of the loss by the cell state.
   *
   * @var struct vector *d_c.
   */
  struct vector *d_c;

  /**
   * The gradient by the raw output.
   *
   * @var struct vector *d_y.
   */
  struct vector *d_y;

  /**
   * The gradient by the forget gate's sum, before its sigmoid.
   *
   * @var struct vector *d_f.
   */
  struct vector *d_f;

  /**
   * The gradient by the input gate's sum, before its sigmoid.
   *
   * @var struct vector *d_i.
   */
  struct vector *d_i;

  /**
   * The gradient by the candidate's sum, before its tanh.
   *
   * @var struct vector *d_g.
   */
  struct vector *d_g;

  /**
   * The gradient by the output gate's sum, before its sigmoid.
   *
   * @var struct vector *d_o.
   */
  struct vector *d_o;
};

/**
 * Create the workspace of a cell's sizes.
 *
 * @param const struct lstm_cell *cell
 *   The cell, whose sizes are set.
 *
 * @return struct lstm_cell_workspace*
 *   The workspace, which lstm_internal_workspace_destroy() frees; otherwise NULL, when the memory is missing.
 */
struct lstm_cell_workspace *lstm_internal_workspace_create(const struct lstm_cell *cell);

/**
 * Free a workspace, also when only a part of it was created.
 *
 * @param struct lstm_cell_workspace *workspace
 *   The workspace, or NULL to do nothing.
 */
void lstm_internal_workspace_destroy(struct lstm_cell_workspace *workspace);

/**
 * Compute one step forward, with the formulas at lstm_cell_forward().
 *
 * @param const struct lstm_cell *cell
 *   The cell.
 * @param struct lstm_cell_timestamp *step
 *   The step, whose cache_x and in_c are set. Its gates, its states after the step and its outputs are
 *   written.
 */
void lstm_internal_cell_compute_step(const struct lstm_cell *cell, struct lstm_cell_timestamp *step);

/**
 * Compute one step backward: add its part to the gradient, and take the gradients by the states from
 * after the step to before it.
 *
 * With dh and dc, the gradients by the two states after the step:
 *
 *   dy = scale * the step's error       dWy += dy * h'     dby += dy
 *   h_ = dh + Wy' * dy
 *   c_ = dc + h_ * o * (1 - tanh(c)^2)
 *   do = h_ * tanh(c) * o * (1 - o)
 *   df = c_ * (the c before) * f * (1 - f)
 *   di = c_ * g * i * (1 - i)
 *   dg = c_ * i * (1 - g^2)
 *   dW += d * x'  and  db += d          for each of the four gates
 *   dc = c_ * f
 *   dh = the states' part of Wf' * df + Wi' * di + Wc' * dg + Wo' * do
 *
 * docs/ has the derivation: LSTM-Backpropagation-Through-Time, as a PDF and as a picture.
 *
 * @param struct lstm_cell *cell
 *   The cell. Its workspace holds dh and dc, first those after the step and then those before it.
 * @param const struct lstm_cell_timestamp *step
 *   The step, after its forward pass, with its error when an answer was expected.
 * @param double scale
 *   What the step's error is multiplied with, such as 1 divided by the number of answers.
 * @param struct lstm_cell_trainable_params *gradients
 *   The gradient that the step's part is added to.
 */
void lstm_internal_cell_compute_step_gradients(struct lstm_cell *cell, const struct lstm_cell_timestamp *step, double scale, struct lstm_cell_trainable_params *gradients);

#endif // LSTM_CELL_COMPUTE_H
