#include <stdlib.h>
#include <json.h>
#include <matrixmath_serializer.h>
#include "../include/lstm.h"
#include "lstm_cell_timestamp.h"

/**
 * Serializes properties of an LSTM cell to a JSON object.
 *
 * This function serializes the properties of an lstm_cell structure and adds them as key-value
 * pairs to a provided JSON object.
 *
 * @param struct lstm_cell *cell
 *   Pointer to the lstm_cell structure containing the properties to serialize.
 * @param struct json *json_cell
 *   Pointer to the JSON object where the serialized properties will be added.
 *
 * @return int
 *   Returns 0 if all properties were successfully serialized and added to the JSON object,
 *   otherwise returns 1 if any serialization or addition failed.
 */
static int lstm_serialize_properties(struct lstm_cell *cell, struct json *json_cell) {
  // Validate input parameters.
  if (cell == NULL || json_cell == NULL) {
    return 1;
  }
  // Define JSON properties.
  struct json *properties[] = {
    json_object_number("units", cell->units),
    json_object_number("input_size", cell->input_size),
    json_object_number("output_size", cell->output_size),
    json_object_number("states_size", cell->states_size),
    json_object_number("offset", cell->offset),
    json_object_number_string("learning_rate", cell->learning_rate)
  };
  int size = sizeof(properties) / sizeof(properties[0]);
  // Add JSON properties to the JSON cell.
  if (json_push_multiple(json_cell, properties, size) == 1) {
    json_destroy_multiple(properties, size);
    return 1;
  }
  // Return success reponse.
  return 0;
}

/**
 * Serializes the trainable parameters of an LSTM cell to a JSON object.
 *
 * This function takes an lstm_cell structure and serializes its trainable parameters,
 * adding them as key-value pairs to a provided JSON object. Trainable parameters typically
 * include weights and biases that are updated during the training process of the LSTM model.
 *
 * @param struct lstm_cell *cell
 *   Pointer to the lstm_cell structure containing the trainable parameters to serialize.
 *   The structure must be properly initialized and contain valid data.
 * @param struct json *json_cell
 *   Pointer to the JSON object where the serialized parameters will be added.
 *   This object should be pre-allocated and ready to receive the new key-value pairs.
 *
 * @return int
 *   Returns 0 if all trainable parameters were successfully serialized and added to the
 *   JSON object. Returns 1 if any serialization or addition failed, which can occur if
 *   memory allocation fails or if there is an issue with the JSON object.
 */
static int lstm_serialize_trainable_params(struct lstm_cell *cell, struct json *json_cell) {
  // Validate input parameters.
  if (cell == NULL || json_cell == NULL) {
    return 1;
  }
  struct lstm_cell_trainable_params *params = cell->params;
  if (params == NULL) {
    // Cell has not trainable params defined yet, stop here.
    return 0;
  }
  // Create the JSON object for the trainable parameters.
  struct json *json_params = json_object("lstm_cell_trainable_params", NULL);
  if (json_params == NULL) {
    return 1;
  }
  // Define JSON trainable parameters.
  struct json *trainable_params[] = {
    matrix_serialize_to_json_object("w_f", params->w_f),
    vector_serialize_to_json_object("b_f", params->b_f),
    matrix_serialize_to_json_object("w_i", params->w_i),
    vector_serialize_to_json_object("b_i", params->b_i),
    matrix_serialize_to_json_object("w_c", params->w_c),
    vector_serialize_to_json_object("b_c", params->b_c),
    matrix_serialize_to_json_object("w_o", params->w_o),
    vector_serialize_to_json_object("b_o", params->b_o),
    matrix_serialize_to_json_object("w_y", params->w_y),
    vector_serialize_to_json_object("b_y", params->b_y)
  };
  int size = sizeof(trainable_params) / sizeof(trainable_params[0]);
  // Add JSON trainable parameters to the JSON parameters object.
  if (json_push_multiple(json_params, trainable_params, size) == 1) {
    json_destroy_multiple(trainable_params, size);
    return 1;
  }
  // Add the JSON params object to the JSON cell.
  json_push(json_cell, json_params);
  // Return success reponse.
  return 0;
}

/**
 * Serializes the outputs and the caches of a timestamp, and adds them to its JSON object.
 *
 * @param struct lstm_cell_timestamp *timestamp
 *   Pointer to the timestamp, whose outputs are set.
 * @param struct json *jtimestamp
 *   Pointer to the JSON object of the timestamp.
 *
 * @return int
 *   Returns 0 on success, otherwise 1.
 */
static int lstm_serialize_timestamp_outputs(struct lstm_cell_timestamp *timestamp, struct json *jtimestamp) {
  // Define and serialize optional properties.
  struct json *optional_properties[] = {
    vector_serialize_to_json_object("out_h", timestamp->out_h),
    vector_serialize_to_json_object("out_c", timestamp->out_c),
    vector_serialize_to_json_object("output", timestamp->output),
    vector_serialize_to_json_object("cache_f", timestamp->cache_f),
    vector_serialize_to_json_object("cache_i", timestamp->cache_i),
    vector_serialize_to_json_object("cache_c", timestamp->cache_c),
    vector_serialize_to_json_object("cache_o", timestamp->cache_o),
    vector_serialize_to_json_object("cache_x", timestamp->cache_x)
  };
  int optional_size = sizeof(optional_properties) / sizeof(optional_properties[0]);
  // Check for any serialization failures and free allocated memory if necessary.
  for (int j = 0; j < optional_size; ++j) {
    if (optional_properties[j] == NULL) {
      // Cleanup on failure.
      json_destroy_multiple(optional_properties, optional_size);
      return 1;
    }
  }
  // Add JSON optional properties to the JSON timestamp object.
  if (json_push_multiple(jtimestamp, optional_properties, optional_size) == 1) {
    json_destroy_multiple(optional_properties, optional_size);
    return 1;
  }
  // The properties are part of the timestamp now.
  return 0;
}

/**
 * Serializes a single LSTM cell timestamp to a JSON object.
 *
 * This function takes an lstm_cell_timestamp structure and serializes its properties,
 * adding them as key-value pairs to a provided JSON object.
 *
 * @param struct lstm_cell_timestamp *timestamp
 *   Pointer to the lstm_cell_timestamp structure containing the properties to serialize.
 *
 * @return struct json*
 *   Returns the JSON object, otherwise returns NULL if the serialization failed.
 */
static struct json *lstm_serialize_timestamp(struct lstm_cell_timestamp *timestamp) {
  // Validate input parameters.
  if (timestamp == NULL) {
    return NULL;
  }
  // Create an empty JSON object to represent the timestamp.
  struct json *jtimestamp = json_empty_object();
  if (jtimestamp == NULL) {
    // Allocation failure.
    return NULL;
  }
  // Define and serialize required properties.
  struct json *required_properties[] = {
    json_object_number("id", timestamp->id),
    vector_serialize_to_json_object("in_h", timestamp->in_h),
    vector_serialize_to_json_object("in_c", timestamp->in_c),
  };
  int required_size = sizeof(required_properties) / sizeof(required_properties[0]);
  // Check for any serialization failures and free allocated memory if necessary.
  for (int i = 0; i < required_size; ++i) {
    if (required_properties[i] == NULL) {
      // Cleanup on failure.
      json_destroy_multiple(required_properties, required_size);
      json_destroy(jtimestamp);
      return NULL;
    }
  }
  // Add JSON required properties to the JSON timestamp object.
  if (json_push_multiple(jtimestamp, required_properties, required_size) == 1) {
    json_destroy_multiple(required_properties, required_size);
    json_destroy(jtimestamp);
    return NULL;
  }
  // If there are no optional properties (out_h and out_c are NULL), return early.
  if (timestamp->out_h == NULL || timestamp->out_c == NULL) {
    // Optional properties are absent, return the serialized JSON object.
    return jtimestamp;
  }
  // Add the optional properties; without them the timestamp is incomplete.
  if (lstm_serialize_timestamp_outputs(timestamp, jtimestamp) == 1) {
    json_destroy(jtimestamp);
    return NULL;
  }
  // Return the successfully serialized JSON timestamp object.
  return jtimestamp;
}

/**
 * Serializes the timestamps of an LSTM cell to a JSON object.
 *
 * This function takes an lstm_cell structure and serializes its timestamps,
 * adding them as key-value pairs to a provided JSON object.
 *
 * @param struct lstm_cell *cell
 *   Pointer to the lstm_cell structure containing the timestamps to serialize.
 *   The structure must be properly initialized and contain valid data.
 * @param struct json *jcell
 *   Pointer to the JSON object where the serialized timestamps will be added.
 *   This object should be pre-allocated and ready to receive the new key-value pairs.
 *
 * @return int
 *   Returns 0 if all timestamps were successfully serialized and added to the
 *   JSON object. Returns 1 if any serialization or addition failed, which can occur if
 *   memory allocation fails or if there is an issue with the JSON object.
 */
static int lstm_serialize_timestamps(struct lstm_cell *cell, struct json *jcell) {
  // Validate input parameters.
  if (cell == NULL || jcell == NULL) {
    return 1;
  }
  // Validate if timestamps are present.
  if (cell->timestamps == NULL || cell->units <= 0) {
    return 0;
  }
  // Create the JSON array for the timestamps.
  struct json *jarray = json_array();
  if (jarray == NULL) {
    return 1;
  }

  // Rewind the iterator to the beginning of the timestamp array.
  struct lstm_cell_timestamp *timestamp = lstm_cell_timestamps_reset(cell);
  // Iterate through all timestamps and serialize each one.
  while (timestamp != NULL) {
    // Serialize the current timestamp.
    struct json *jtimestamp = lstm_serialize_timestamp(timestamp);
    // Serialize the current timestamp.
    if (jtimestamp == NULL) {
      json_destroy(jarray);
      return 1;
    }
    // Add the serialized timestamp object to the timestamps array.
    json_push(jarray, jtimestamp);
    // Move the iterator to the next timestamp.
    timestamp = lstm_cell_timestamps_next(cell);
  }
  // Create the JSON object for the timestamps property.
  struct json *jtimestamps = json_object("timestamps", jarray);
  if (jtimestamps == NULL) {
    json_destroy(jarray);
    return 1;
  }
  // Add the JSON timestamps object to the parent JSON cell object.
  json_push(jcell, jtimestamps);
  // Return success response.
  return 0;
}

/**
 * Converts an lstm_cell object into a JSON object.
 *
 * This function combines the serialized properties, trainable parameters, and timestamps
 * of an lstm_cell into a single JSON object.
 *
 * @param struct lstm_cell *cell
 *   A pointer to the lstm_cell structure to be converted into a JSON object.
 *
 * @return struct json*
 *   Returns the JSON object representing the lstm_cell. Returns NULL if any part of the
 *   conversion process fails.
 */
static struct json *convert_lstm_cell_to_json_object(struct lstm_cell *cell) {
  // Validate input parameters.
  if (cell == NULL) {
    return NULL;
  }
  // Create the JSON object for the LSTM cell.
  struct json *json_cell = json_object("lstm_cell", NULL);
  if (json_cell == NULL) {
    return NULL;
  }
  // Serialize properties of the LSTM cell to the JSON object.
  if (lstm_serialize_properties(cell, json_cell) == 1) {
    json_destroy(json_cell);
    return NULL;
  }
  // Serialize trainable params of the LSTM cell to the JSON object.
  if (lstm_serialize_trainable_params(cell, json_cell) == 1) {
    json_destroy(json_cell);
    return NULL;
  }
  // Serialize timestamps of the LSTM cell to the JSON object.
  if (lstm_serialize_timestamps(cell, json_cell) == 1) {
    json_destroy(json_cell);
    return NULL;
  }
  // Return the JSON cell representation.
  return json_cell;
}

/** {@inheritdoc} */
char *lstm_serialize(struct lstm_cell *cell) {
  // Convert the lstm_cell object to a JSON object.
  struct json *json_cell = convert_lstm_cell_to_json_object(cell);
  if (json_cell == NULL) {
    return NULL;
  }
  // Encode the JSON object.
  char *data = json_encode(json_cell);
  // Free the memory.
  json_destroy(json_cell);
  // Return the serialized cell.
  return data;
}
