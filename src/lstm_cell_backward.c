/**
 * @file lstm_cell_backward.c
 * @brief The backward pass, backpropagation through time: the error of each step goes back through the
 *   steps before it, from the last one to the first, and gives the gradient of every weight.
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
 *   dW += d * x'  and  db += d          for each of the four gates
 *   dc = c_ * f
 *   dh = the states' part of Wf' * df + Wi' * di + Wc' * dg + Wo' * do
 *
 * docs/ has the derivation: LSTM-Backpropagation-Through-Time, as a PDF and as a picture.
 */

#include <math.h>
#include <activation.h>
#include <allocator.h>
#include "lstm_cell.h"
#include "lstm_cell_backward.h"
#include "lstm_cell_parameters.h"
#include "lstm_log.h"
#include "lstm_output.h"
#include "lstm_vectors.h"

/**
 * What the backward pass keeps from one step to the one before it. The names are those of the formulas
 * above.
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

/** {@inheritdoc} */
struct lstm_cell_workspace *lstm_internal_workspace_create(const struct lstm_cell *cell) {
  struct lstm_cell_workspace *workspace = allocator_allocate_zeroed(1, sizeof *workspace);
  if (workspace == NULL) {
    return NULL;
  }
  struct vector **const by_state[] = {&workspace->d_h, &workspace->d_c, &workspace->d_f, &workspace->d_i, &workspace->d_g, &workspace->d_o};
  struct vector **const by_output[] = {&workspace->d_y};
  int status = lstm_internal_create_vectors(by_state, sizeof(by_state) / sizeof(by_state[0]), cell->states_size);
  status |= lstm_internal_create_vectors(by_output, 1, cell->output_size);
  if (status != 0) {
    lstm_internal_workspace_destroy(workspace);
    return NULL;
  }
  return workspace;
}

/** {@inheritdoc} */
void lstm_internal_workspace_destroy(struct lstm_cell_workspace *workspace) {
  if (workspace == NULL) {
    return;
  }

  // vector_destroy() does nothing for NULL.
  vector_destroy(workspace->d_h);
  vector_destroy(workspace->d_c);
  vector_destroy(workspace->d_y);
  vector_destroy(workspace->d_f);
  vector_destroy(workspace->d_i);
  vector_destroy(workspace->d_g);
  vector_destroy(workspace->d_o);
  allocator_free(workspace);
}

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
  if (output->count != cell->output_size) {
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
  int columns = gradient.weights->columns;
  const double *values = x->items;
  for (int row = 0; row < gradient.weights->rows; row++) {
    double *row_gradient = &gradient.weights->items[(size_t)row * (size_t)columns];
    double by_sum = d->items[row];
    for (int column = 0; column < columns; column++) {
      row_gradient[column] += by_sum * values[column];
    }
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
 *   The gradient that it is added to. Its numbers belong to the last columns, as many as it has. A gate
 *   reads the input first, whose gradient nobody needs.
 */
static void add_input_gradient(const struct matrix *w, const struct vector *d, struct vector *d_x) {
  int count = d_x->count;
  int first_column = w->columns - count;
  double *gradient = d_x->items;
  for (int row = 0; row < w->rows; row++) {
    const double *weights = &w->items[((size_t)row * (size_t)w->columns) + (size_t)first_column];
    double by_sum = d->items[row];
    for (int column = 0; column < count; column++) {
      gradient[column] += weights[column] * by_sum;
    }
  }
}

/**
 * Compute the gradients by the sums of the four gates, and the one by the cell state before the step.
 *
 * @param const struct lstm_cell_step *step
 *   The step.
 * @param struct lstm_cell_workspace *workspace
 *   The workspace. Its d_h is h_ of the formulas, and its d_c the gradient by the cell state after the
 *   step, which becomes the one before it.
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

    // By the sum of each gate.
    workspace->d_o->items[j] = by_h * state_tanh * o * (1.0 - o);
    workspace->d_f->items[j] = by_c * step->cell_state_before->items[j] * f * (1.0 - f);
    workspace->d_i->items[j] = by_c * g * i * (1.0 - i);
    workspace->d_g->items[j] = by_c * i * (1.0 - (g * g));

    // By the cell state before the step.
    workspace->d_c->items[j] = by_c * f;
  }
}

/**
 * Add the part of a step's own output to the gradient, and to the gradient by its hidden state.
 *
 * @param struct lstm_cell *cell
 *   The cell. The d_h of its workspace is dh of the formulas, and becomes h_.
 * @param const struct lstm_cell_step *step
 *   The step, which has an answer and its error.
 * @param double scale
 *   What the step's error is multiplied with.
 * @param struct lstm_cell_trainable_params *sum
 *   The gradient that the part is added to.
 */
static void add_output_part(struct lstm_cell *cell, const struct lstm_cell_step *step, double scale, struct lstm_cell_trainable_params *sum) {
  struct vector *d_y = cell->workspace->d_y;
  for (int i = 0; i < d_y->count; i++) {
    d_y->items[i] = scale * step->error->items[i];
  }
  add_layer_gradient(d_y, step->hidden_state_after, sum->layers[LSTM_CELL_OUTPUT]);
  add_input_gradient(cell->params->layers[LSTM_CELL_OUTPUT].weights, d_y, cell->workspace->d_h);
}

/**
 * Add the part of a step's four gates to the gradient.
 *
 * @param const struct lstm_cell_workspace *workspace
 *   The workspace, with the gradients by the sums of the gates.
 * @param const struct lstm_cell_step *step
 *   The step.
 * @param struct lstm_cell_trainable_params *sum
 *   The gradient that the part is added to.
 */
static void add_gates_part(const struct lstm_cell_workspace *workspace, const struct lstm_cell_step *step, struct lstm_cell_trainable_params *sum) {
  add_layer_gradient(workspace->d_f, step->gate_input, sum->layers[LSTM_FORGET_GATE]);
  add_layer_gradient(workspace->d_i, step->gate_input, sum->layers[LSTM_INPUT_GATE]);
  add_layer_gradient(workspace->d_g, step->gate_input, sum->layers[LSTM_CANDIDATE]);
  add_layer_gradient(workspace->d_o, step->gate_input, sum->layers[LSTM_OUTPUT_GATE]);
}

/**
 * Compute the gradient by the hidden state before a step, which reached the loss through all four gates.
 *
 * @param const struct lstm_cell_trainable_params *parameters
 *   The cell's weights and biases.
 * @param struct lstm_cell_workspace *workspace
 *   The workspace, with the gradients by the sums of the gates. Its d_h is written.
 */
static void compute_hidden_gradient(const struct lstm_cell_trainable_params *parameters, struct lstm_cell_workspace *workspace) {
  for (int j = 0; j < workspace->d_h->count; j++) {
    workspace->d_h->items[j] = 0.0;
  }
  add_input_gradient(parameters->layers[LSTM_FORGET_GATE].weights, workspace->d_f, workspace->d_h);
  add_input_gradient(parameters->layers[LSTM_INPUT_GATE].weights, workspace->d_i, workspace->d_h);
  add_input_gradient(parameters->layers[LSTM_CANDIDATE].weights, workspace->d_g, workspace->d_h);
  add_input_gradient(parameters->layers[LSTM_OUTPUT_GATE].weights, workspace->d_o, workspace->d_h);
}

/**
 * Go one step back: add the step's part to the gradient, and take the gradients by the states from after
 * the step to before it.
 *
 * @param struct lstm_cell *cell
 *   The cell. Its workspace holds dh and dc, first those after the step and then those before it.
 * @param const struct lstm_cell_step *step
 *   The step, after its forward pass, with its error when an answer was expected.
 * @param double scale
 *   What the step's error is multiplied with, such as 1 divided by the number of answers.
 * @param struct lstm_cell_trainable_params *sum
 *   The gradient that the step's part is added to.
 */
static void go_back_one_step(struct lstm_cell *cell, const struct lstm_cell_step *step, double scale, struct lstm_cell_trainable_params *sum) {
  if (step->has_answer != 0) {
    add_output_part(cell, step, scale, sum);
  }
  compute_gate_gradients(step, cell->workspace);
  add_gates_part(cell->workspace, step, sum);
  compute_hidden_gradient(cell->params, cell->workspace);
}

/** {@inheritdoc} */
void lstm_internal_cell_add_gradients(struct lstm_cell *cell, double scale, const struct lstm_cell *next, struct lstm_cell_trainable_params *sum) {
  // When nothing comes after the last step, its states have no gradient from there.
  for (int j = 0; j < cell->states_size; j++) {
    cell->workspace->d_h->items[j] = (next == NULL) ? 0.0 : next->workspace->d_h->items[j];
    cell->workspace->d_c->items[j] = (next == NULL) ? 0.0 : next->workspace->d_c->items[j];
  }
  for (int i = cell->step_count - 1; i >= 0; i--) {
    go_back_one_step(cell, cell->steps[i], scale, sum);
  }
}

/** {@inheritdoc} */
struct lstm_cell_training_result lstm_internal_cell_measure(struct lstm_cell *cell, struct vector *const *outputs) {
  double loss_sum = 0.0;
  double accuracy_sum = 0.0;
  int answer_count = 0;
  for (int i = 0; i < cell->step_count; i++) {
    const double *expected = (outputs[i] == NULL) ? NULL : outputs[i]->items;
    loss_sum += lstm_internal_cell_compare_step(cell, i, expected);
    if (expected != NULL) {
      accuracy_sum += lstm_internal_output_accuracy(cell->output_kind, cell->steps[i]->output, expected);
      answer_count++;
    }
  }

  // The loss is the mean over the answers, and so is its gradient.
  lstm_internal_parameters_clear(cell->gradients);
  lstm_internal_cell_add_gradients(cell, 1.0 / answer_count, NULL, cell->gradients);
  double loss = loss_sum / answer_count;
  double perplexity = (cell->output_kind == LSTM_OUTPUT_CLASS) ? exp(loss) : (double)NAN;
  struct lstm_cell_training_result result = {.loss = loss, .perplexity = perplexity, .accuracy = accuracy_sum / answer_count};
  return result;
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
struct lstm_cell_trainable_params *lstm_cell_backward(struct lstm_cell *cell, struct vector *const *outputs) {
  if (check_backward(cell, outputs) != 0) {
    return NULL;
  }
  struct lstm_cell_training_result result = lstm_internal_cell_measure(cell, outputs);
  if (isnan(result.loss)) {
    lstm_internal_log_refusal("An expected output is the error of a step, which the backward pass writes.");
    return NULL;
  }
  if (!lstm_internal_parameters_are_finite(cell->gradients)) {
    lstm_internal_log_refusal("The gradient isn't finite. An expected output or a weight may be too large.");
    return NULL;
  }
  return cell->gradients;
}
