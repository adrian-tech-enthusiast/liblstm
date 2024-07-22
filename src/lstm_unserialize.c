#include <stdlib.h>
#include <json.h>
#include <matrixmath_serializer.h>
#include "../include/lstm.h"
#include "lstm_cell_timestamp.h"

/**
 * Extracts properties from a JSON object and creates an LSTMCell instance.
 *
 * This function retrieves various properties required to initialize an LSTMCell
 * from a JSON object. These properties include units, input_size, output_size,
 * cell_state_size, hidden_size, offset, and learning_rate. If any of these properties
 * are missing or cannot be retrieved, the function returns NULL.
 *
 * @param struct json *json_cell
 *   Pointer to the JSON object containing the LSTMCell properties.
 *
 * @return struct LSTMCell*
 *   Returns a pointer to the created LSTMCell object, or NULL if extraction failed.
 */
static struct LSTMCell *_lstm_unserialize_properties(struct json *json_cell) {
  // Check for valid input parameter.
  if (json_cell == NULL) {
    return NULL;
  }
  // Extract "units" property from the JSON Object.
  void *number = json_get_number(json_cell, "units");
  if (number == NULL) {
    return NULL;
  }
  int units = json_number_value_to_int(number);
  // Extract "input_size" property from the JSON Object.
  number = json_get_number(json_cell, "input_size");
  if (number == NULL) {
    return NULL;
  }
  int input_size = json_number_value_to_int(number);
  // Extract "output_size" property from the JSON Object.
  number = json_get_number(json_cell, "output_size");
  if (number == NULL) {
    return NULL;
  }
  int output_size = json_number_value_to_int(number);
  // Extract "cell_state_size" property from the JSON Object.
  number = json_get_number(json_cell, "cell_state_size");
  if (number == NULL) {
    return NULL;
  }
  int cell_state_size = json_number_value_to_int(number);
  // Extract "hidden_size" property from the JSON Object.
  number = json_get_number(json_cell, "hidden_size");
  if (number == NULL) {
    return NULL;
  }
  int hidden_size = json_number_value_to_int(number);
  // Extract "offset" property from the JSON Object.
  number = json_get_number(json_cell, "offset");
  if (number == NULL) {
    return NULL;
  }
  int offset = json_number_value_to_int(number);
  // Extract "learning_rate" property from the JSON Object.
  number = json_get_number_string(json_cell, "learning_rate");
  if (number == NULL) {
    return NULL;
  }
  long double learning_rate = json_number_string_value_to_long_double(number);
  // Create the LSTM cell instance with the extracted properties.
  struct LSTMCell *cell = lstm_cell_create(units, input_size, output_size, cell_state_size, hidden_size, learning_rate);
  if (cell == NULL) {
    return NULL;
  }
  // Set the offset.
  cell->offset = offset;
  // Returns the LSTMCell object.
  return cell;
}

/**
 * Extracts trainable parameters from a JSON object and sets them in the LSTMCell object.
 *
 * @param struct json *json_cell
 *   Pointer to the JSON object containing the trainable parameters.
 * @param struct LSTMCell *cell
 *   Pointer to the LSTMCell structure where the parameters will be set.
 *
 * @return int
 *   Returns 0 if successful, otherwise 1 if an error occurred.
 */
static int _lstm_unserialize_trainable_params(struct json *json_cell, struct LSTMCell *cell) {
  // Check for valid input parameters.
  if (json_cell == NULL || cell == NULL) {
    return 1;
  }
  // Extract the trainable parameters JSON object.
  struct json *json_params = json_get_object(json_cell, "LSTMCellTrainableParams");
  if (json_params == NULL) {
    return 1;
  }
  // Get the list of Cell trainable parameters.
  struct LSTMCellTrainableParams *params = cell->params;
  if (params == NULL) {
    return 1;
  }
  // Unserialize each trainable parameter and check for errors.
  if (matrix_set_from_json_object(params->w_f, "w_f", json_params) == 1) {
    return 1;
  }
  if (vector_set_from_json_object(params->b_f, "b_f", json_params) == 1) {
    return 1;
  }
  if (matrix_set_from_json_object(params->w_i, "w_i", json_params) == 1) {
    return 1;
  }
  if (vector_set_from_json_object(params->b_i, "b_i", json_params) == 1) {
    return 1;
  }
  if (matrix_set_from_json_object(params->w_c, "w_c", json_params) == 1) {
    return 1;
  }
  if (vector_set_from_json_object(params->b_c, "b_c", json_params) == 1) {
    return 1;
  }
  if (matrix_set_from_json_object(params->w_o, "w_o", json_params) == 1) {
    return 1;
  }
  if (vector_set_from_json_object(params->b_o, "b_o", json_params) == 1) {
    return 1;
  }
  if (matrix_set_from_json_object(params->w_y, "w_y", json_params) == 1) {
    return 1;
  }
  if (vector_set_from_json_object(params->b_y, "b_y", json_params) == 1) {
    return 1;
  }
  // Return a success response.
  return 0;
}

/**
 * Unserializes a JSON object into an LSTMCellTimestamp object.
 *
 * This function extracts properties from the given JSON object and initializes
 * the specified LSTMCellTimestamp object with these properties.
 *
 * @param struct json *jtimestamp
 *   A pointer to the JSON object representing the LSTMCellTimestamp to unserialize.
 * @param struct LSTMCellTimestamp *timestamp
 *   A pointer to the LSTMCellTimestamp object that will be initialized.
 *
 * @return int
 *   Returns 0 on success, or 1 if an error occurs during unserialization.
 */
static int _lstm_unserialize_timestamp(struct json *jtimestamp, struct LSTMCellTimestamp *timestamp) {
  // Check for valid input parameters.
  if (jtimestamp == NULL || timestamp == NULL) {
    return 1;
  }
  // Set "id" property from the JSON Object.
  void *number = json_get_number(jtimestamp, "id");
  if (number == NULL) {
    return 1;
  }
  timestamp->id = json_number_value_to_int(number);
  // Set "in_h" property from the JSON Object.
  timestamp->in_h = vector_get_and_unserialize_from_json_object("in_h", jtimestamp);
  if (timestamp->in_h == NULL) {
    return 1;
  }
  // Set "in_c" property from the JSON Object.
  timestamp->in_c = vector_get_and_unserialize_from_json_object("in_c", jtimestamp);
  if (timestamp->in_c == NULL) {
    return 1;
  }
  // Set "out_h" property from the JSON Object.
  timestamp->out_h = vector_get_and_unserialize_from_json_object("out_h", jtimestamp);
  if (timestamp->out_h == NULL) {
    return 1;
  }
  // Set "out_c" property from the JSON Object.
  timestamp->out_c = vector_get_and_unserialize_from_json_object("out_c", jtimestamp);
  if (timestamp->out_c == NULL) {
    return 1;
  }
  // Set "output" property from the JSON Object.
  timestamp->output = vector_get_and_unserialize_from_json_object("output", jtimestamp);
  if (timestamp->output == NULL) {
    return 1;
  }
  // Set "cache_f" property from the JSON Object.
  timestamp->cache_f = vector_get_and_unserialize_from_json_object("cache_f", jtimestamp);
  if (timestamp->cache_f == NULL) {
    return 1;
  }
  // Set "cache_i" property from the JSON Object.
  timestamp->cache_i = vector_get_and_unserialize_from_json_object("cache_i", jtimestamp);
  if (timestamp->cache_i == NULL) {
    return 1;
  }
  // Set "cache_c" property from the JSON Object.
  timestamp->cache_c = vector_get_and_unserialize_from_json_object("cache_c", jtimestamp);
  if (timestamp->cache_c == NULL) {
    return 1;
  }
  // Set "cache_o" property from the JSON Object.
  timestamp->cache_o = vector_get_and_unserialize_from_json_object("cache_o", jtimestamp);
  if (timestamp->cache_o == NULL) {
    return 1;
  }
  // Set "cache_x" property from the JSON Object.
  timestamp->cache_x = vector_get_and_unserialize_from_json_object("cache_x", jtimestamp);
  if (timestamp->cache_x == NULL) {
    return 1;
  }
  // Return a success response.
  return 0;
}

/**
 * Extracts and unserializes timestamp data from a JSON object and sets it in the LSTMCell.
 *
 * This function initializes the timestamps in the LSTMCell object by unserializing
 * timestamp data from the JSON object. If the cell is not trained or timestamps are
 * absent from the JSON, the function handles it gracefully.
 *
 * @param struct json *json_cell
 *   Pointer to the JSON object containing the timestamps.
 * @param struct LSTMCell *cell
 *   Pointer to the LSTMCell structure where the timestamps will be set.
 *
 * @return int
 *   Returns 0 if successful, or 1 if an error occurred during unserialization.
 */
static int _lstm_unserialize_timestamps(struct json *json_cell, struct LSTMCell *cell) {
  // Check for valid input parameters.
  if (json_cell == NULL || cell == NULL) {
    return 1;
  }
  // Check if timestamps are already initialized.
  if (cell->timestamps != NULL) {
    // Error: Timestamps already set.
    return 1;
  }
  // Ensure the LSTMCell has units defined.
  if (cell->units <= 0) {
    return 0;
  }
  // Retrieve the timestamps array from the JSON object.
  struct json *json_timestamps = json_get_array(json_cell, "timestamps");
  if (json_timestamps == NULL || json_timestamps->value == NULL) {
    // No timestamps to process for an untrained cell.
    return 0;
  }
  // Initialize the timestamps in the LSTMCell.
  if (lstm_cell_timestamps_init(cell) == 1) {
    // Error: Initialization of timestamps failed.
    return 1;
  }
  // Iterate over each timestamp and unserialize it.
  struct LSTMCellTimestamp *timestamp = lstm_cell_timestamps_current(cell);
  struct json *jtimestamp = json_timestamps->value;
  while (timestamp != NULL && jtimestamp != NULL) {
    if (_lstm_unserialize_timestamp(jtimestamp, timestamp) == 1) {
      // Error: Unserialization of timestamp failed.
      lstm_cell_timestamps_destroy(cell);
      return 1;
    }
    // Move to the next timestamp.
    jtimestamp = json_timestamps->next;
    lstm_cell_timestamps_next(cell);
    timestamp = lstm_cell_timestamps_current(cell);
  }
  // Return Success Response.
  return 0;
}

/**
 * Converts a JSON object into an LSTMCell object.
 *
 * This function extracts properties, trainable parameters, and timestamps from
 * the JSON object and initializes a new LSTMCell object using this data.
 *
 * @param struct json *json_cell
 *   Pointer to the JSON object representing the LSTMCell.
 *
 * @return struct LSTMCell*
 *   Returns a pointer to the newly created LSTMCell object, or NULL if the conversion failed.
 */
static struct LSTMCell *_convert_json_object_to_lstm_cell(struct json *json_cell) {
  // Check for valid input parameters.
  if (json_cell == NULL) {
    return NULL;
  }
  // Unserialize LSTMCell properties.
  struct LSTMCell *cell = _lstm_unserialize_properties(json_cell);
  if (cell == NULL) {
    return NULL;
  }
  // Unserialize trainable parameters for the LSTM cell.
  if (_lstm_unserialize_trainable_params(json_cell, cell) == 1) {
    lstm_cell_destroy(cell);
    return NULL;
  }
  // Unserialize timestamps of the LSTM cell from the JSON object.
  if (_lstm_unserialize_timestamps(json_cell, cell) == 1) {
    lstm_cell_destroy(cell);
    return NULL;
  }
  // Successfully created LSTMCell object.
  return cell;
}

/**
 * {@inheritdoc}
 */
struct LSTMCell *lstm_unserialize(char *data) {
  // Decode the JSON string into a JSON object.
  struct json *json_object = json_decode(data);
  if (json_object == NULL) {
    return NULL;
  }
  // Get the parent LSTM cell JSON object.
  struct json *json_cell = json_get_object(json_object, "LSTMCell");
  if (json_cell == NULL) {
    return NULL;
  }
  // Convert the JSON object to an LSTMCell object.
  struct LSTMCell *cell = _convert_json_object_to_lstm_cell(json_cell);
  // Free memory allocated for JSON object.
  json_destroy(json_object);
  // Return the unserialized LSTMCell object.
  return cell;
}
