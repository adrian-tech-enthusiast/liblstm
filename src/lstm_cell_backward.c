/*
  +----------------------------------------------------------------------+
  | Copyright 2024-2026 Adrián Morelos                                   |
  +----------------------------------------------------------------------+
  | This source file is subject to the Apache License 2.0 that is        |
  | bundled with this package in the file LICENSE, and is available      |
  | through the World Wide Web at                                        |
  | <https://www.apache.org/licenses/LICENSE-2.0>.                       |
  |                                                                      |
  | SPDX-License-Identifier: Apache-2.0                                  |
  +----------------------------------------------------------------------+
  | Author: Adrián Morelos <https://github.com/adrian-tech-enthusiast>   |
  +----------------------------------------------------------------------+
*/

/**
 * @file lstm_cell_backward.c
 * @brief The backward pass, backpropagation through time: the error of each step goes back through
 *   the steps before it, from the last one to the first, and gives the gradient of every weight.
 *
 * With dh and dc, the gradients by the two states after a step, one step back computes:
 *
 *   dy = scale * the step's error       dWy += dy * h'     dby += dy
 *   h_ = dh + Wy' * dy
 *   c_ = dc + h_ * o * (1 - tanh(c)^2)
 *   do = h_ * tanh(c) * o * (1 - o)
 *   df = c_ * (the c before) * f * (1 - f)
 *   di = c_ * g * i * (1 - i)
 *   dg = c_ * i * (1 - g^2)
 *   dW += d * x'  and  db += d          for each of the three gates and for the candidate, g
 *   dc = c_ * f
 *   dh = the states' part of Wf' * df + Wi' * di + Wc' * dg + Wo' * do
 *
 * docs/ has the derivation: LSTM-Backpropagation-Through-Time, as a PDF and as a picture.
 */

#include <math.h>
#include <activation.h>
#include <num.h>
#include "lstm_cell.h"
#include "lstm_cell_backward.h"
#include "lstm_cell_parameters.h"
#include "lstm_cell_workspace.h"
#include "lstm_log.h"
#include "lstm_output.h"

/**
 * Check the expected output of one step, and log the reason when it is refused.
 *
 * @param const struct lstm_cell *cell
 *   The cell.
 * @param const struct vector *output
 *   The expected output.
 *
 * @return int
 *   0 when the cell can learn from it; otherwise 1.
 */
static int check_output(const struct lstm_cell *cell, const struct vector *output) {
  if (!vector_has_values(output) || output->count != cell->output_size) {
    return lstm_internal_refuse("An expected output needs output_size numbers.");
  }
  if (!lstm_internal_output_is_allowed(cell->output_kind, output->items, cell->output_size)) {
    return lstm_internal_refuse("An expected output isn't finite, or isn't a probability where the cell gives one.");
  }
  return 0;
}

/** {@inheritdoc} */
int lstm_internal_cell_check_outputs(const struct lstm_cell *cell, struct vector *const *outputs, int step_count) {
  if (outputs == NULL) {
    return lstm_internal_refuse("There are no expected outputs.");
  }
  int answer_count = 0;
  for (int i = 0; i < step_count; i++) {
    if (outputs[i] == NULL) {
      continue;
    }
    if (check_output(cell, outputs[i]) != 0) {
      return 1;
    }
    answer_count++;
  }
  if (answer_count == 0) {
    return lstm_internal_refuse("At least one step needs an expected output.");
  }
  return 0;
}

/** {@inheritdoc} */
double lstm_internal_cell_compare_step(struct lstm_cell *cell, int index, const double *expected) {
  struct lstm_cell_step *step = cell->steps[index];
  if (expected == NULL) {
    step->has_answer = 0;
    return 0.0;
  }
  step->has_answer = 1;
  return lstm_internal_output_loss(cell->output_kind, step->raw_output, expected, step->error);
}

/**
 * Add d * x' to the gradient of a layer's weights, and d to the one of its bias.
 *
 * @param const struct vector *d
 *   The gradient by the layer's sum, a number for each row.
 * @param const struct vector *x
 *   What the layer read, a number for each column.
 * @param struct lstm_layer gradient
 *   The gradient of the layer.
 */
static void add_layer_gradient(const struct vector *d, const struct vector *x, struct lstm_layer gradient) {
  size_t columns = (size_t)gradient.weights->columns;
  for (int row = 0; row < gradient.weights->rows; row++) {
    double *row_gradient = &gradient.weights->items[(size_t)row * columns];
    double by_sum = d->items[row];
    num_add_multiple(by_sum, x->items, row_gradient, columns);
    gradient.bias->items[row] += by_sum;
  }
}

/**
 * Add W' * d to the gradient by what a layer read, for the last columns of W only.
 *
 * @param const struct matrix *w
 *   The weights: W.
 * @param const struct vector *d
 *   The gradient by the layer's sum, a number for each row.
 * @param struct vector *d_x
 *   The gradient that it is added to. Its numbers belong to the last columns, as many as it has.
 *   The columns before them read the input, whose gradient nobody needs.
 */
static void add_input_gradient(const struct matrix *w, const struct vector *d, struct vector *d_x) {
  int count = d_x->count;
  int first_column = w->columns - count;
  for (int row = 0; row < w->rows; row++) {
    const double *weights = &w->items[((size_t)row * (size_t)w->columns) + (size_t)first_column];
    num_add_multiple(d->items[row], weights, d_x->items, (size_t)count);
  }
}

/**
 * Compute the gradients by the sums of the gates and of the candidate, and the one by the cell
 * state before the step.
 *
 * @param const struct lstm_cell_step *step
 *   The step.
 * @param struct lstm_cell_workspace *workspace
 *   The workspace. Its d_h is h_ of the formulas, and its d_c the gradient by the cell state after
 *   the step, which becomes the one before it.
 */
static void compute_gate_gradients(const struct lstm_cell_step *step, struct lstm_cell_workspace *workspace) {
  for (int j = 0; j < step->cell_state_after->count; j++) {
    double f = step->forget_gate->items[j];
    double i = step->input_gate->items[j];
    double g = step->candidate->items[j];
    double o = step->output_gate->items[j];
    double state_tanh = activation_tanh(step->cell_state_after->items[j]);

    // By the hidden state, and through it and the next step by the cell state.
    double by_h = workspace->d_h->items[j];
    double by_c = workspace->d_c->items[j] + (by_h * o * (1.0 - (state_tanh * state_tanh)));

    // By the sum of each gate, and of the candidate.
    workspace->d_o->items[j] = by_h * state_tanh * o * (1.0 - o);
    workspace->d_f->items[j] = by_c * step->cell_state_before->items[j] * f * (1.0 - f);
    workspace->d_i->items[j] = by_c * g * i * (1.0 - i);
    workspace->d_g->items[j] = by_c * i * (1.0 - (g * g));

    // By the cell state before the step.
    workspace->d_c->items[j] = by_c * f;
  }
}

/**
 * Add the part of a step's own output to the cell's gradient, and to the gradient by its hidden
 * state.
 *
 * @param struct lstm_cell *cell
 *   The cell. The d_h of its workspace is dh of the formulas, and becomes h_.
 * @param const struct lstm_cell_step *step
 *   The step, which has an answer and its error.
 * @param double scale
 *   What the step's error is multiplied with.
 */
static void add_output_part(struct lstm_cell *cell, const struct lstm_cell_step *step, double scale) {
  struct vector *d_y = cell->workspace->d_y;
  num_scale(scale, step->error->items, d_y->items, (size_t)d_y->count);
  add_layer_gradient(d_y, step->hidden_state_after, cell->gradients->layers[LSTM_CELL_OUTPUT]);
  add_input_gradient(cell->params->layers[LSTM_CELL_OUTPUT].weights, d_y, cell->workspace->d_h);
}

/**
 * Add the part of a step's gates and of its candidate to the cell's gradient.
 *
 * @param const struct lstm_cell *cell
 *   The cell. Its workspace has the gradients by their sums.
 * @param const struct lstm_cell_step *step
 *   The step.
 */
static void add_gates_part(const struct lstm_cell *cell, const struct lstm_cell_step *step) {
  const struct lstm_cell_workspace *workspace = cell->workspace;
  const struct lstm_layer *gradients = cell->gradients->layers;
  add_layer_gradient(workspace->d_f, step->gate_input, gradients[LSTM_FORGET_GATE]);
  add_layer_gradient(workspace->d_i, step->gate_input, gradients[LSTM_INPUT_GATE]);
  add_layer_gradient(workspace->d_g, step->gate_input, gradients[LSTM_CANDIDATE]);
  add_layer_gradient(workspace->d_o, step->gate_input, gradients[LSTM_OUTPUT_GATE]);
}

/**
 * Compute the gradient by the hidden state before a step, which reached the loss through all three
 * gates and the candidate.
 *
 * @param const struct lstm_cell_trainable_params *parameters
 *   The cell's weights and biases.
 * @param struct lstm_cell_workspace *workspace
 *   The workspace, with the gradients by their sums. Its d_h is written.
 */
static void compute_hidden_gradient(const struct lstm_cell_trainable_params *parameters, struct lstm_cell_workspace *workspace) {
  num_fill(0.0, workspace->d_h->items, (size_t)workspace->d_h->count);
  add_input_gradient(parameters->layers[LSTM_FORGET_GATE].weights, workspace->d_f, workspace->d_h);
  add_input_gradient(parameters->layers[LSTM_INPUT_GATE].weights, workspace->d_i, workspace->d_h);
  add_input_gradient(parameters->layers[LSTM_CANDIDATE].weights, workspace->d_g, workspace->d_h);
  add_input_gradient(parameters->layers[LSTM_OUTPUT_GATE].weights, workspace->d_o, workspace->d_h);
}

/**
 * Go one step back: add the part of its gates and its candidate to the cell's gradient, and take
 * the gradients by the states from after the step to before it.
 *
 * @param struct lstm_cell *cell
 *   The cell. Its workspace holds dh and dc, first those after the step and then those before it.
 *   The step's own output is in dh already.
 * @param const struct lstm_cell_step *step
 *   The step, after its forward pass.
 */
static void go_back_one_step(struct lstm_cell *cell, const struct lstm_cell_step *step) {
  compute_gate_gradients(step, cell->workspace);
  add_gates_part(cell, step);
  compute_hidden_gradient(cell->params, cell->workspace);
}

/** {@inheritdoc} */
void lstm_internal_cell_add_gradients(struct lstm_cell *cell, double scale) {
  // Nothing comes after the last step, so its states have no gradient from there.
  size_t count = (size_t)cell->states_size;
  num_fill(0.0, cell->workspace->d_h->items, count);
  num_fill(0.0, cell->workspace->d_c->items, count);
  for (int i = cell->step_count - 1; i >= 0; i--) {
    const struct lstm_cell_step *step = cell->steps[i];
    if (step->has_answer != 0) {
      add_output_part(cell, step, scale);
    }
    go_back_one_step(cell, step);
  }
}

/** {@inheritdoc} */
void lstm_internal_cell_add_gradients_before(struct lstm_cell *cell, const struct lstm_cell *next) {
  size_t count = (size_t)cell->states_size;
  num_copy(next->workspace->d_h->items, cell->workspace->d_h->items, count);
  num_copy(next->workspace->d_c->items, cell->workspace->d_c->items, count);
  for (int i = cell->step_count - 1; i >= 0; i--) {
    go_back_one_step(cell, cell->steps[i]);
  }
}

/**
 * Count the steps of the last sequence that have an expected output.
 *
 * @param const struct lstm_cell *cell
 *   The cell, after lstm_internal_cell_compare_step() for each step.
 *
 * @return int
 *   How many there are.
 */
static int count_answers(const struct lstm_cell *cell) {
  int answer_count = 0;
  for (int i = 0; i < cell->step_count; i++) {
    answer_count += (cell->steps[i]->has_answer != 0) ? 1 : 0;
  }
  return answer_count;
}

/** {@inheritdoc} */
double lstm_internal_cell_compare_steps(struct lstm_cell *cell, struct vector *const *outputs) {
  double loss_sum = 0.0;
  for (int i = 0; i < cell->step_count; i++) {
    const double *expected = (outputs[i] == NULL) ? NULL : outputs[i]->items;
    loss_sum += lstm_internal_cell_compare_step(cell, i, expected);
  }
  return loss_sum / count_answers(cell);
}

/** {@inheritdoc} */
void lstm_internal_cell_compute_gradient(struct lstm_cell *cell) {
  // The loss is the mean over the answers, and so is its gradient.
  double scale = 1.0 / count_answers(cell);
  lstm_internal_parameters_clear(cell->gradients);
  lstm_internal_cell_add_gradients(cell, scale);
}

/**
 * Check that the backward pass can start, and log the reason when it can't.
 *
 * @param const struct lstm_cell *cell
 *   The cell, or NULL.
 * @param struct vector *const *outputs
 *   The expected output of each step.
 *
 * @return int
 *   0 when it can; otherwise 1.
 */
static int check_backward(const struct lstm_cell *cell, struct vector *const *outputs) {
  if (lstm_internal_cell_is_missing(cell) || cell->step_count == 0) {
    return lstm_internal_refuse("The backward pass needs a cell that has run a sequence since its last update.");
  }
  if (!lstm_internal_output_is_known(cell->output_kind)) {
    return lstm_internal_refuse(LSTM_UNKNOWN_OUTPUT_REASON);
  }
  return lstm_internal_cell_check_outputs(cell, outputs, cell->step_count);
}

/** {@inheritdoc} */
struct lstm_cell_trainable_params* lstm_cell_backward(struct lstm_cell *cell, struct vector *const *outputs) {
  if (check_backward(cell, outputs) != 0) {
    return NULL;
  }
  double loss = lstm_internal_cell_compare_steps(cell, outputs);
  if (isnan(loss)) {
    lstm_internal_log_refusal("An expected output is the error of a step, which the backward pass writes.");
    return NULL;
  }
  lstm_internal_cell_compute_gradient(cell);
  if (!lstm_internal_parameters_are_finite(cell->gradients)) {
    lstm_internal_log_refusal(LSTM_GRADIENT_REASON);
    return NULL;
  }
  return cell->gradients;
}
