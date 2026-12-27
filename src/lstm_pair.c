#include <limits.h>
#include <math.h>
#include <allocator.h>
#include "../include/lstm.h"
#include "lstm_cell.h"
#include "lstm_cell_parameters.h"
#include "lstm_gradient_limit.h"
#include "lstm_log.h"
#include "lstm_model.h"
#include "lstm_output.h"
#include "lstm_pair.h"
#include "lstm_sequence.h"

/** {@inheritdoc} */
int lstm_internal_pair_check_options(const struct lstm_model_options *encoder, const struct lstm_model_options *decoder) {
  if (encoder == NULL || decoder == NULL) {
    lstm_internal_log_refusal("A new pair needs the options of both models.");
    return 1;
  }
  if (encoder->states_size != decoder->states_size) {
    lstm_internal_log_refusal("The two models of a pair need the same states_size: the decoder starts from the encoder's states.");
    return 1;
  }
  if (encoder->gradient_limit != decoder->gradient_limit) {
    lstm_internal_log_refusal("The two models of a pair need the same gradient_limit: it holds for both together.");
    return 1;
  }
  if (decoder->output != LSTM_OUTPUT_CLASS || decoder->input_size != decoder->output_size) {
    lstm_internal_log_refusal("The decoder of a pair gives classes and reads them again, so it needs as many inputs as outputs.");
    return 1;
  }
  return 0;
}

/** {@inheritdoc} */
struct lstm_pair *lstm_internal_pair_join(struct lstm_model *encoder, struct lstm_model *decoder) {
  struct lstm_pair *pair = allocator_allocate(1, sizeof *pair);
  if (pair == NULL) {
    lstm_internal_log_refusal("There is no memory for a pair.");
    lstm_model_destroy(encoder);
    lstm_model_destroy(decoder);
    return NULL;
  }
  pair->encoder = encoder;
  pair->decoder = decoder;
  pair->class_input = vector_create(decoder->cell->input_size);
  if (pair->class_input == NULL) {
    lstm_internal_log_refusal("There is no memory for a pair.");
    lstm_pair_destroy(pair);
    return NULL;
  }
  return pair;
}

/** {@inheritdoc} */
struct lstm_pair *lstm_pair_create(const struct lstm_model_options *encoder, const struct lstm_model_options *decoder, vector_uniform_function uniform, void *state) {
  if (lstm_internal_pair_check_options(encoder, decoder) != 0) {
    return NULL;
  }

  // A model that isn't created has said why.
  struct lstm_model *first = lstm_model_create(encoder, uniform, state);
  if (first == NULL) {
    return NULL;
  }
  struct lstm_model *second = lstm_model_create(decoder, uniform, state);
  if (second == NULL) {
    lstm_model_destroy(first);
    return NULL;
  }
  return lstm_internal_pair_join(first, second);
}

/** {@inheritdoc} */
void lstm_pair_destroy(struct lstm_pair *pair) {
  if (pair == NULL) {
    return;
  }

  // These do nothing for NULL.
  lstm_model_destroy(pair->encoder);
  lstm_model_destroy(pair->decoder);
  vector_destroy(pair->class_input);
  allocator_free(pair);
}

/**
 * Set the decoder's next input to zeros.
 *
 * @param struct lstm_pair *pair
 *   The pair.
 */
static void clear_class_input(struct lstm_pair *pair) {
  for (int i = 0; i < pair->class_input->capacity; i++) {
    pair->class_input->items[i] = 0.0;
  }
}

/**
 * Run a question through the encoder, and let the decoder start from its last states.
 *
 * @param struct lstm_pair *pair
 *   The pair, whose models have room for their sequences.
 * @param const struct matrix *input
 *   The question, which is checked.
 *
 * @return int
 *   0 on success; otherwise 1, when an output isn't a finite number.
 */
static int read_question(struct lstm_pair *pair, const struct matrix *input) {
  const struct lstm_cell *encoder = pair->encoder->cell;
  if (lstm_internal_sequence_run(pair->encoder->cell, input) != 0) {
    return 1;
  }
  const struct lstm_cell_timestamp *last = encoder->timestamps[input->rows - 1];
  struct lstm_cell_timestamp *first = pair->decoder->cell->timestamps[0];
  for (int j = 0; j < encoder->states_size; j++) {
    first->in_h->items[j] = last->out_h->items[j];
    first->in_c->items[j] = last->out_c->items[j];
  }
  clear_class_input(pair);
  return 0;
}

/**
 * Run a question and its right answer through the pair, and add the gradient of the loss to both models'.
 *
 * @param struct lstm_pair *pair
 *   The pair, whose models have room for their sequences.
 * @param const struct matrix *input
 *   The question, which is checked.
 * @param const struct matrix *expected
 *   The right answer, which is checked.
 * @param double share
 *   The sequence's share of the update: 1 divided by the number of sequences.
 * @param double *loss_out
 *   Where the loss is written, the mean over the steps of the answer.
 *
 * @return int
 *   0 on success; otherwise 1, when an output isn't a finite number.
 */
static int learn_sequence(struct lstm_pair *pair, const struct matrix *input, const struct matrix *expected, double share, double *loss_out) {
  if (read_question(pair, input) != 0) {
    return 1;
  }

  // The decoder reads the right class of the step before, whatever it has said itself.
  struct lstm_cell *decoder = pair->decoder->cell;
  double loss_sum = 0.0;
  const double *read = pair->class_input->items;
  for (int step = 0; step < expected->rows; step++) {
    if (lstm_internal_cell_run_step(decoder, step, read) != 0) {
      return 1;
    }
    read = lstm_internal_sequence_row(expected, step);
    loss_sum += lstm_internal_cell_compare_step(decoder, step, read);
  }
  decoder->step_count = expected->rows;
  lstm_internal_cell_add_gradients(decoder, share / expected->rows, NULL, decoder->gradients);

  // No step of the encoder ever has an expected output, so its gradient comes from the decoder's first
  // states only.
  lstm_internal_cell_add_gradients(pair->encoder->cell, share, decoder, pair->encoder->cell->gradients);
  *loss_out = loss_sum / expected->rows;
  return 0;
}

/**
 * Check the sequences of a training, and make room for the longest question and the longest answer.
 *
 * @param struct lstm_pair *pair
 *   The pair.
 * @param struct matrix *const *inputs
 *   The questions.
 * @param struct matrix *const *expected
 *   The answers.
 * @param size_t sequence_count
 *   How many there are.
 *
 * @return int
 *   0 when the pair can learn from them; otherwise 1, and the reason is logged.
 */
static int prepare_sequences(struct lstm_pair *pair, struct matrix *const *inputs, struct matrix *const *expected, size_t sequence_count) {
  struct lstm_cell *encoder = pair->encoder->cell;
  struct lstm_cell *decoder = pair->decoder->cell;
  int most_read = 0;
  int most_written = 0;
  for (size_t i = 0; i < sequence_count; i++) {
    if (lstm_internal_sequence_check_input(encoder, inputs[i]) != 0 || lstm_internal_sequence_check_expected(decoder, expected[i], INT_MAX) != 0) {
      return 1;
    }
    most_read = (inputs[i]->rows > most_read) ? inputs[i]->rows : most_read;
    most_written = (expected[i]->rows > most_written) ? expected[i]->rows : most_written;
  }
  if (lstm_internal_cell_reserve_steps(encoder, most_read) != 0) {
    return 1;
  }
  return lstm_internal_cell_reserve_steps(decoder, most_written);
}

/** {@inheritdoc} */
int lstm_pair_train(struct lstm_pair *pair, struct matrix *const *inputs, struct matrix *const *expected, size_t sequence_count, double *loss_out) {
  if (pair == NULL) {
    lstm_internal_log_refusal("There is no pair to train.");
    return 1;
  }
  if (inputs == NULL || expected == NULL || sequence_count == 0) {
    lstm_internal_log_refusal("A training needs at least one sequence, with its input and its expected output.");
    return 1;
  }
  if (prepare_sequences(pair, inputs, expected, sequence_count) != 0) {
    return 1;
  }

  // The mean of the losses, and its gradient by the weights of both models.
  struct lstm_cell *encoder = pair->encoder->cell;
  struct lstm_cell *decoder = pair->decoder->cell;
  lstm_internal_parameters_clear(encoder->gradients);
  lstm_internal_parameters_clear(decoder->gradients);
  double share = 1.0 / (double)sequence_count;
  double loss_sum = 0.0;
  for (size_t i = 0; i < sequence_count; i++) {
    double loss = 0.0;
    if (learn_sequence(pair, inputs[i], expected[i], share, &loss) != 0) {
      return 1;
    }
    loss_sum += loss;
  }
  struct lstm_cell_trainable_params *const parts[] = {encoder->gradients, decoder->gradients};
  lstm_internal_gradient_limit(parts, 2, pair->encoder->gradient_limit);

  // Both models change, or none. The encoder's update looks at its own weights first.
  if (!isfinite(loss_sum) || lstm_internal_cell_is_update_finite(decoder, decoder->gradients) == 0) {
    lstm_internal_log_refusal("The loss of a training or a new weight isn't a finite number. The learning rate may be too high.");
    return 1;
  }
  if (lstm_cell_update_trainable_params(encoder, encoder->gradients) != 0) {
    return 1;
  }
  (void)lstm_cell_update_trainable_params(decoder, decoder->gradients); // It is checked above.
  if (loss_out != NULL) {
    *loss_out = loss_sum * share;
  }
  return 0;
}

/** {@inheritdoc} */
struct matrix *lstm_pair_predict(struct lstm_pair *pair, const struct matrix *input, int step_count) {
  if (pair == NULL || step_count < 1) {
    lstm_internal_log_refusal("A prediction needs a pair, and at least one step for the answer.");
    return NULL;
  }
  struct lstm_cell *decoder = pair->decoder->cell;
  if (lstm_internal_sequence_check_input(pair->encoder->cell, input) != 0) {
    return NULL;
  }
  if (lstm_internal_cell_reserve_steps(pair->encoder->cell, input->rows) != 0 || lstm_internal_cell_reserve_steps(decoder, step_count) != 0) {
    return NULL;
  }
  struct matrix *output = matrix_create(step_count, decoder->output_size);
  if (output == NULL) {
    lstm_internal_log_refusal("There is no memory for a prediction.");
    return NULL;
  }

  // The answer, one class after the other. Each one is the decoder's next input.
  int status = read_question(pair, input);
  for (int step = 0; step < step_count && status == 0; step++) {
    status = lstm_internal_cell_run_step(decoder, step, pair->class_input->items);
    const double *probabilities = decoder->timestamps[step]->output->items;
    double *row = &output->items[(size_t)step * (size_t)output->columns];
    for (int i = 0; i < output->columns; i++) {
      row[i] = probabilities[i];
    }
    int likeliest = lstm_internal_output_find_largest(probabilities, output->columns);
    clear_class_input(pair);
    pair->class_input->items[likeliest] = 1.0;
  }
  if (status != 0) {
    matrix_destroy(output);
    return NULL;
  }
  return output;
}
