#include <stdio.h>
#include <math.h>
#include <allocator.h>
#include "lstm_cell_training_result.h"
#include "lstm_cell_timestamp.h"

/** {@inheritdoc} */
struct lstm_cell_training_result *lstm_cell_training_result_create(double loss, double perplexity, double accuracy) {
  // Allocate memory for the training result structure.
  struct lstm_cell_training_result *result = allocator_allocate(1, sizeof *result);
  if (result == NULL) {
    // Memory allocation failed.
    return NULL;
  }
  // Set object properties.
  result->loss = loss;
  result->perplexity = perplexity;
  result->accuracy = accuracy;
  // Return the LSTM cell training result object.
  return result;
}

/** {@inheritdoc} */
void lstm_cell_training_result_destroy(struct lstm_cell_training_result *training_result) {
  if (training_result != NULL) {
    allocator_free(training_result);
  }
}

/**
 * Calculate the mean squared error loss between predicted and expected outputs.
 *
 * @param struct vector *predicted_output
 *   The predicted output vector.
 * @param struct vector *expected_output
 *   The expected output vector.
 *
 * @return double
 *   The calculated loss value.
 */
static double calculate_timestamp_loss(struct vector *predicted_output, struct vector *expected_output) {
  int num_elements = expected_output->capacity;
  if (num_elements == 0) {
    return 0.0;
  }
  double diff, square_diff, timestamp_loss = 0.0;
  double *expected_val, *predicted_val;
  for (size_t i = 0; i < num_elements; i++) {
    expected_val = vector_get(expected_output, i);
    predicted_val = vector_get(predicted_output, i);
    if (expected_val != NULL && predicted_val != NULL) {
      diff = *expected_val - *predicted_val;
      square_diff = diff * diff;
      timestamp_loss += square_diff;
    }
  }
  // Return the mean squared error.
  return timestamp_loss / num_elements;
}

/**
 * Calculate the accuracy of the predicted output against the expected output.
 *
 * @param struct vector *predicted_output
 *   The predicted output vector.
 * @param struct vector *expected_output
 *   The expected output vector.
 *
 * @return double
 *   The accuracy as a decimal value.
 */
static double calculate_timestamp_accuracy(struct vector *predicted_output, struct vector *expected_output) {
  int num_elements = expected_output->capacity;
  if (num_elements == 0) {
    return 0.0;
  }
  int correct_predictions = 0;
  double diff;
  double *expected_val, *predicted_val;
  for (size_t i = 0; i < num_elements; i++) {
    expected_val = vector_get(expected_output, i);
    predicted_val = vector_get(predicted_output, i);
    if (expected_val != NULL && predicted_val != NULL) {
      diff = *expected_val - *predicted_val;
      // Use a small tolerance for floating-point comparison.
      if (fabs(diff) < 0.001) {
        correct_predictions++;
      }
      // Print the Expected vs Predicted value.
      printf("> Expected: %.13f - Predicted: %.13f\n", *expected_val, *predicted_val);
    }
  }
  // Return the accuracy.
  return (double)correct_predictions / num_elements;
}

/** {@inheritdoc} */
struct lstm_cell_training_result *lstm_cell_training_result_compute(struct lstm_cell *cell, struct vector **outputs) {
  // Initialize loss and accuracy to zero.
  double loss = 0.0;
  double accuracy = 0.0;
  // Rewind timestamps to the beginning.
  struct lstm_cell_timestamp *timestamp = lstm_cell_timestamps_reset(cell);
  // Variables to hold expected and predicted outputs and their respective losses and accuracies.
  struct vector *expected_output, *predicted_output;
  double timestamp_loss, timestamp_accuracy;
  // Iterate through the cell timestamps and compute the loss and accuracy at each timestamp.
  while (timestamp != NULL) {
    expected_output = outputs[timestamp->id];
    predicted_output = timestamp->output;
    // Calculate and accumulate timestamp loss.
    timestamp_loss = calculate_timestamp_loss(predicted_output, expected_output);
    loss += timestamp_loss;
    // Calculate and accumulate timestamp accuracy.
    timestamp_accuracy = calculate_timestamp_accuracy(predicted_output, expected_output);
    accuracy += timestamp_accuracy;
    // Move to the next timestamp.
    timestamp = lstm_cell_timestamps_next(cell);
  }
  // Compute the average loss and accuracy.
  loss = loss / cell->units;
  accuracy = accuracy / cell->units;
  // Compute perplexity from the loss (using softmax entropy if applicable).
  double perplexity = exp(loss);
  // Create and return the result object.
  return lstm_cell_training_result_create(loss, perplexity, accuracy);
}

/** {@inheritdoc} */
void lstm_cell_training_result_print(struct lstm_cell_training_result *training_result) {
  // Move cursor up 6 lines and clear them (Assuming the output takes 6 lines).
  printf("\033[6A"); // Move cursor up 6 lines.
  // Clear the current lines by using \033[K to clear from the cursor to the end of each line.
  printf("\033[K---------------------------------------\n");          // Clear and print separator.
  printf("\033[KLoss       = %.13f\n", training_result->loss);       // Print loss and clear line.
  printf("\033[KPerplexity = %.13f\n", training_result->perplexity); // Print perplexity and clear line.
  printf("\033[KAccuracy   = %.13f\n", training_result->accuracy);   // Print accuracy and clear line.
  printf("\033[K---------------------------------------\n\n");        // Print separator and clear line.
  // Flush output to ensure it's printed immediately.
  fflush(stdout);
}
