#include <stdlib.h>
#include <math.h>
#include "lstm_cell_training_result.h"
#include "lstm_cell_timestamp.h"

/**
 * {@inheritdoc}
 */
struct LSTMCellTrainingResult *lstm_cell_training_result_create(long double loss, long double perplexity, long double accuracy) {
  // Allocate memory.
  size_t result_size = sizeof(struct LSTMCellTrainingResult);
  struct LSTMCellTrainingResult *result = (struct LSTMCellTrainingResult *)malloc(result_size);
  if (result == NULL) {
    return NULL;
  }
  // Set object properties.
  result->loss = loss;
  result->perplexity = perplexity;
  result->accuracy = accuracy;
  // Return the LSTM cell training result object.
  return result;
}

/**
 * {@inheritdoc}
 */
void lstm_cell_training_result_destroy(struct LSTMCellTrainingResult *training_result) {
  if (training_result == NULL) {
    // Uninitialized object.
    return;
  }
  free(training_result);
  training_result = NULL;
}

long double calculate_timestamp_loss(struct vector *predicted_output, struct vector *expected_output) {
  int n = expected_output->capacity;
  long double diff, square_diff, timestamp_loss = 0;
  for (size_t i = 0; i < n; i++) {
    diff = vector_getl(expected_output, i) - vector_getl(predicted_output, i);
    square_diff = diff * diff;
    timestamp_loss += square_diff;
  }
  timestamp_loss = timestamp_loss * (1 / n);
  return timestamp_loss;
}

long double calculate_timestamp_accuracy(struct vector *predicted_output, struct vector *expected_output) {
  int n = expected_output->capacity;
  int correct = 0;
  long double diff;
  for (size_t i = 0; i < n; i++) {
    diff = vector_getl(expected_output, i) - vector_getl(predicted_output, i);
    // Use a small tolerance for floating-point comparison.
    if (fabs(diff) < 0.001) {
      correct++;
    }
  }
  return (long double)correct / n;
}

/**
 * {@inheritdoc}
 */
struct LSTMCellTrainingResult *lstm_cell_training_result_compute(struct LSTMCell *cell, struct vector **outputs) {
  // Initialize loss and accuracy to zero.
  long double loss = 0;
  long double accuracy = 0;
  // Rewind timestamps to the beginning.
  lstm_cell_timestamps_rewind(cell);
  struct LSTMCellTimestamp *timestamp = lstm_cell_timestamps_current(cell);
  // Variables to hold expected and predicted outputs and their respective losses and accuracies.
  struct vector *expected_output, *predicted_output;
  long double timestamp_loss, timestamp_accuracy;
  // Iterate through the cell timestamps and compute the loss and accuracy at each timestamp.
  while (timestamp != NULL) {
    expected_output = outputs[timestamp->id];
    predicted_output = timestamp->output;
    // Calculate the timestamp loss.
    timestamp_loss = calculate_timestamp_loss(predicted_output, expected_output);
    // Add the timestamp loss to the overall loss.
    loss += timestamp_loss;
    // Calculate the timestamp accuracy.
    timestamp_accuracy = calculate_timestamp_accuracy(predicted_output, expected_output);
    // Add the timestamp loss to the overall accuracy.
    accuracy += timestamp_accuracy;
    // Move to the next timestamp.
    lstm_cell_timestamps_next(cell);
    timestamp = lstm_cell_timestamps_current(cell);
  }
  // Compute the average loss.
  loss = loss / cell->units;
  // Compute the average accuracy.
  accuracy = accuracy / cell->units;
  // Compute perplexity from the loss.
  long double perplexity = expl(loss);
  // Create and return the result object.
  return lstm_cell_training_result_create(loss, perplexity, accuracy);
}
