#include <logger.h>
#include "lstm_cell_internal.h"
#include "lstm_output.h"
#include "lstm_sequence.h"

/**
 * Log why a sequence is refused.
 *
 * @param const char *reason
 *   The reason.
 */
static void log_refusal(const char *reason) {
  logger_log(LOGGER_ERROR, "lstm", reason, 0);
}

/** {@inheritdoc} */
const double *lstm_sequence_row(const struct matrix *matrix, int row) {
  return &matrix->items[(size_t)row * (size_t)matrix->columns];
}

/** {@inheritdoc} */
int lstm_sequence_check_input(const struct lstm_cell *cell, const struct matrix *input) {
  if (input == NULL || input->rows < 1 || input->columns != cell->input_size) {
    log_refusal("A sequence needs a matrix with input_size columns, and a row for each step.");
    return 1;
  }
  for (int row = 0; row < input->rows; row++) {
    const double *numbers = lstm_sequence_row(input, row);
    if (lstm_cell_are_finite(numbers, cell->input_size) == 0) {
      log_refusal("An input of a sequence isn't a finite number.");
      return 1;
    }
  }
  return 0;
}

/** {@inheritdoc} */
int lstm_sequence_check_expected(const struct lstm_cell *cell, const struct matrix *expected, int most_rows) {
  if (expected == NULL || expected->columns != cell->output_size) {
    log_refusal("A sequence needs a matrix of expected outputs with output_size columns.");
    return 1;
  }
  if (expected->rows < 1 || expected->rows > most_rows) {
    log_refusal("A sequence needs from one expected output to as many as it has steps.");
    return 1;
  }
  for (int row = 0; row < expected->rows; row++) {
    const double *answer = lstm_sequence_row(expected, row);
    if (lstm_output_accepts(cell->output_kind, answer, cell->output_size) == 0) {
      log_refusal("An expected output of a sequence isn't finite, or isn't a probability where the model gives one.");
      return 1;
    }
  }
  return 0;
}

/** {@inheritdoc} */
int lstm_sequence_run(struct lstm_cell *cell, const struct matrix *input) {
  for (int step = 0; step < input->rows; step++) {
    const double *numbers = lstm_sequence_row(input, step);
    if (lstm_cell_run_step(cell, step, numbers) != 0) {
      return 1;
    }
  }
  cell->step_count = input->rows;
  return 0;
}
