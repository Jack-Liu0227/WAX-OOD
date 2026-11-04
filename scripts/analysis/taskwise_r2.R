#!/usr/bin/env Rscript

# Canonical R implementation of the independent task-wise Figure S4
# decomposition. Figure 2c remains the separate pooled analysis.

options(stringsAsFactors = FALSE)

all_arguments <- commandArgs()
script_argument <- grep("^--file=", all_arguments, value = TRUE)
if (length(script_argument) == 0L) stop("Unable to resolve this R script")
script_path <- sub("^--file=", "", script_argument[[1]])
script_dir <- normalizePath(dirname(script_path), winslash = "/", mustWork = TRUE)
repository_root <- normalizePath(file.path(script_dir, "../.."), winslash = "/", mustWork = TRUE)
trailing_arguments <- commandArgs(trailingOnly = TRUE)

input_path <- if (length(trailing_arguments) >= 1L) {
  trailing_arguments[[1]]
} else {
  file.path(repository_root, "Model_Results/v1/support/framework/model_runs_raw_nrmse.csv")
}
output_dir <- if (length(trailing_arguments) >= 2L) {
  trailing_arguments[[2]]
} else {
  file.path(repository_root, "output/reproduction/Figure_S3/source_data")
}
bootstrap_replicates <- if (length(trailing_arguments) >= 3L) as.integer(trailing_arguments[[3]]) else 2000L
bootstrap_seed <- if (length(trailing_arguments) >= 4L) as.integer(trailing_arguments[[4]]) else 42L
output_dpi <- if (length(trailing_arguments) >= 5L) as.integer(trailing_arguments[[5]]) else 600L
if (!is.finite(bootstrap_replicates) || bootstrap_replicates < 1L) {
  stop("bootstrap_replicates must be a positive integer")
}
if (!is.finite(bootstrap_seed) || !is.finite(output_dpi) || output_dpi < 300L) {
  stop("bootstrap_seed must be finite and output_dpi must be at least 300")
}
input_path <- normalizePath(input_path, winslash = "/", mustWork = TRUE)
output_dir <- normalizePath(output_dir, winslash = "/", mustWork = FALSE)
if (!dir.exists(output_dir) && !dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)) {
  stop("Unable to create output directory: ", output_dir)
}

required_columns <- c(
  "task_id", "environment_id", "model_id", "nrmse", "Rx", "Ry",
  "pattern_distance", "hhi", "top1_share", "composition_share"
)
raw_data <- read.csv(
  input_path,
  check.names = FALSE,
  stringsAsFactors = FALSE,
  fileEncoding = "UTF-8-BOM"
)
missing_columns <- setdiff(required_columns, names(raw_data))
if (length(missing_columns) > 0L) {
  stop("Input is missing required columns: ", paste(missing_columns, collapse = ", "))
}

as_finite_numeric <- function(values, column_name) {
  converted <- suppressWarnings(as.numeric(values))
  if (any(!is.finite(converted))) {
    stop("Input contains missing, non-numeric, or non-finite values in ", column_name)
  }
  converted
}

raw_data$nrmse <- as_finite_numeric(raw_data$nrmse, "nrmse")
raw_data$Rx <- as_finite_numeric(raw_data$Rx, "Rx")
raw_data$Ry <- as_finite_numeric(raw_data$Ry, "Ry")
for (field in c("pattern_distance", "hhi", "top1_share", "composition_share")) {
  raw_data[[field]] <- as_finite_numeric(raw_data[[field]], field)
}
for (field in c("task_id", "environment_id", "model_id")) {
  if (any(is.na(raw_data[[field]])) || any(trimws(as.character(raw_data[[field]])) == "")) {
    stop("Input contains missing or empty identifiers in ", field)
  }
  raw_data[[field]] <- as.character(raw_data[[field]])
}

TASK_ORDER <- c(
  "al_uts", "hea_el", "hea_uts", "matbench_steel_ys",
  "steel_el", "steel_uts", "ti_el", "ti_uts"
)
TASK_LABELS <- c(
  al_uts = "Al-UTS",
  hea_el = "HEA-El",
  hea_uts = "HEA-UTS",
  matbench_steel_ys = "Matbench Steel-YS",
  steel_el = "Steel-El",
  steel_uts = "Steel-UTS",
  ti_el = "Ti-El",
  ti_uts = "Ti-UTS"
)
if (nrow(raw_data) != 960L || !setequal(unique(raw_data$task_id), TASK_ORDER)) {
  stop("Expected 960 model-environment records across the eight Figure 2 tasks")
}
MODEL_ORDER <- sort(unique(raw_data$model_id))
raw_data$environment_key <- paste(raw_data$task_id, raw_data$environment_id, sep = "\r")
if (length(unique(raw_data$environment_key)) != 80L) {
  stop("Expected 80 unique task-environment clusters")
}
cluster_counts <- table(raw_data$environment_key)
if (any(cluster_counts != 12L)) {
  stop("Every task-environment cluster must contain exactly 12 model rows")
}
if (length(MODEL_ORDER) != 12L) stop("Expected 12 model levels")
for (field in c("Rx", "Ry", "pattern_distance", "hhi", "top1_share", "composition_share")) {
  spread <- tapply(raw_data[[field]], raw_data$environment_key, function(values) max(values) - min(values))
  if (any(spread > 1e-10)) stop(field, " must be constant within each environment")
}

pattern_fields <- c("pattern_distance", "hhi", "top1_share", "composition_share")
TASK_SCALING <- lapply(TASK_ORDER, function(task) {
  task_indices <- which(raw_data$task_id == task)
  task_environment_rows <- raw_data[task_indices[!duplicated(raw_data$environment_key[task_indices])], , drop = FALSE]
  scaling <- lapply(c("Rx", "Ry", pattern_fields), function(field) {
    mean_value <- mean(task_environment_rows[[field]])
    sd_value <- sqrt(mean((task_environment_rows[[field]] - mean_value)^2))
    if (!is.finite(sd_value) || sd_value <= 0) stop("Cannot standardize ", field, " within task ", task)
    c(mean = mean_value, sd = sd_value)
  })
  names(scaling) <- c("Rx", "Ry", pattern_fields)
  scaling
})
names(TASK_SCALING) <- TASK_ORDER
blocks <- list(
  "Covariate shift" = c("task_z_Rx"),
  "Target shift" = c("task_z_Ry"),
  "WaX pattern" = c("task_z_pattern_distance", "task_z_hhi", "task_z_top1_share", "task_z_composition_share"),
  "Interaction" = c("task_interaction")
)
pattern_descriptors <- unname(blocks[["WaX pattern"]])
top_level_blocks <- c("Model fixed effects", names(blocks), "Residual")

permutations <- function(values) {
  values <- as.character(values)
  if (length(values) == 0L) return(list(character(0)))
  if (length(values) == 1L) return(list(values))
  output <- list()
  output_index <- 1L
  for (index in seq_along(values)) {
    remaining <- values[-index]
    for (tail in permutations(remaining)) {
      output[[output_index]] <- c(values[[index]], tail)
      output_index <- output_index + 1L
    }
  }
  output
}

outer_permutations <- permutations(names(blocks))
inner_permutations <- permutations(pattern_descriptors)

# Standardize environment-level predictors independently within each task. The
# scale is estimated from the original ten environment rows and held fixed in
# bootstrap replicates; model-row replication is never used for scaling.
prepare_task_predictors <- function(frame) {
  for (field in c("Rx", "Ry", pattern_fields)) {
    target_column <- paste0("task_z_", field)
    frame[[target_column]] <- NA_real_
  }
  for (task in TASK_ORDER) {
    task_indices <- which(frame$task_id == task)
    for (field in c("Rx", "Ry", pattern_fields)) {
      scale <- TASK_SCALING[[task]][[field]]
      frame[[paste0("task_z_", field)]][task_indices] <-
        (frame[[field]][task_indices] - scale[["mean"]]) / scale[["sd"]]
    }
  }
  frame$task_interaction <- frame$task_z_Rx * frame$task_z_Ry
  if (any(!is.finite(frame$task_interaction))) stop("Task interaction is not finite")
  frame
}

# Residualize the outcome and every predictor against the task's model fixed
# effects once. All subsequent subset fits use cross-products, which preserves
# the exact OLS R2 values while making the 2,000-replicate bootstrap tractable.
make_task_fit_cache <- function(frame, task) {
  task_frame <- frame[frame$task_id == task, , drop = FALSE]
  baseline_columns <- list(Intercept = rep(1, nrow(task_frame)))
  for (model in MODEL_ORDER[-1L]) {
    baseline_columns[[paste0("model::", model)]] <- as.numeric(task_frame$model_id == model)
  }
  baseline_matrix <- do.call(cbind, lapply(baseline_columns, as.numeric))
  colnames(baseline_matrix) <- names(baseline_columns)
  baseline_qr <- qr(baseline_matrix, tol = 1e-10)
  if (baseline_qr$rank < ncol(baseline_matrix)) stop("rank-deficient model fixed-effects fit for task ", task)

  y <- task_frame$nrmse
  y_centered_ss <- sum((y - mean(y))^2)
  y_residual <- qr.resid(baseline_qr, y)
  baseline_sse <- sum(y_residual^2)
  predictor_names <- unique(unlist(blocks, use.names = FALSE))
  predictor_residuals <- do.call(cbind, lapply(predictor_names, function(predictor) {
    qr.resid(baseline_qr, task_frame[[predictor]])
  }))
  colnames(predictor_residuals) <- predictor_names
  list(
    task = task,
    total_ss = y_centered_ss,
    baseline_sse = baseline_sse,
    predictor_names = predictor_names,
    predictor_residuals = predictor_residuals,
    y_residual = y_residual
  )
}

fit_task_r2 <- function(fit_cache, predictors) {
  predictors <- sort(unique(as.character(predictors)))
  if (length(predictors) == 0L) {
    sse <- fit_cache$baseline_sse
  } else {
    indices <- match(predictors, fit_cache$predictor_names)
    if (anyNA(indices)) stop("unknown predictor in task fit cache")
    nested_matrix <- fit_cache$predictor_residuals[, indices, drop = FALSE]
    nested_fit <- qr(nested_matrix, tol = 1e-10)
    fitted <- qr.fitted(nested_fit, fit_cache$y_residual)
    if (any(!is.finite(fitted))) stop("nested fit produced non-finite fitted values for task ", fit_cache$task)
    sse <- sum((fit_cache$y_residual - fitted)^2)
  }
  r2 <- 1 - sse / fit_cache$total_ss
  if (!is.finite(r2)) stop("task fit produced non-finite R2: ", fit_cache$task)
  list(r2 = r2, total_ss = fit_cache$total_ss, sse = sse)
}

compute_task_decomposition <- function(frame, task) {
  cache <- new.env(parent = emptyenv())
  fit_cache <- make_task_fit_cache(frame, task)
  fit_for <- function(predictors) {
    predictors <- sort(unique(as.character(predictors)))
    key <- if (length(predictors) == 0L) "<baseline>" else paste(predictors, collapse = "|")
    if (exists(key, envir = cache, inherits = FALSE)) return(get(key, envir = cache, inherits = FALSE))
    result <- fit_task_r2(fit_cache, predictors)
    assign(key, result, envir = cache)
    result
  }

  baseline <- fit_for(character(0))
  full <- fit_for(unlist(blocks, use.names = FALSE))
  subsets <- function(values) {
    result <- list(character(0))
    if (length(values)) for (k in seq_along(values)) result <- c(result, combn(values, k, simplify = FALSE))
    result
  }
  weight <- function(k, n) factorial(k) * factorial(n - k - 1L) / factorial(n)
  block_r2 <- setNames(numeric(length(blocks)), names(blocks))
  for (block in names(blocks)) {
    for (preceding in subsets(setdiff(names(blocks), block))) {
      selected <- unlist(blocks[preceding], use.names = FALSE)
      block_r2[block] <- block_r2[block] + weight(length(preceding), length(blocks)) *
        (fit_for(c(selected, blocks[[block]]))$r2 - fit_for(selected)$r2)
    }
  }
  pattern_r2 <- setNames(numeric(length(pattern_descriptors)), pattern_descriptors)
  for (preceding in subsets(setdiff(names(blocks), "WaX pattern"))) {
    selected <- unlist(blocks[preceding], use.names = FALSE)
    outer_weight <- weight(length(preceding), length(blocks))
    for (descriptor in pattern_descriptors) {
      for (inner in subsets(setdiff(pattern_descriptors, descriptor))) {
        before <- c(selected, inner)
        pattern_r2[descriptor] <- pattern_r2[descriptor] + outer_weight *
          weight(length(inner), length(pattern_descriptors)) *
          (fit_for(c(before, descriptor))$r2 - fit_for(before)$r2)
      }
    }
  }
  high_level_r2 <- c("Model fixed effects" = baseline$r2, block_r2, "Residual" = 1 - full$r2)
  if (any(high_level_r2 < -1e-8) || any(pattern_r2 < -1e-8)) {
    stop("Independent task-wise Shapley R2 produced a materially negative allocation for task ", task)
  }
  if (abs(sum(high_level_r2) - 1) > 1e-8) stop("task R2 decomposition does not sum to one: ", task)
  pattern_difference <- abs(sum(pattern_r2) - block_r2[["WaX pattern"]])
  if (!is.finite(pattern_difference) || pattern_difference > 1e-8) {
    stop("WaX descriptor contributions do not recover the task-level pattern block: ", task)
  }
  list(
    task = task,
    total_ss = baseline$total_ss,
    high_level_r2 = high_level_r2,
    pattern_r2 = pattern_r2,
    pattern_difference = pattern_difference
  )
}

compute_decomposition <- function(frame) {
  frame <- prepare_task_predictors(frame)
  task_results <- lapply(TASK_ORDER, function(task) compute_task_decomposition(frame, task))
  names(task_results) <- TASK_ORDER
  high_level_r2 <- do.call(rbind, lapply(task_results, function(result) result$high_level_r2))
  pattern_r2 <- do.call(rbind, lapply(task_results, function(result) result$pattern_r2))
  rownames(high_level_r2) <- TASK_ORDER
  rownames(pattern_r2) <- TASK_ORDER
  task_total_ss <- setNames(vapply(task_results, function(result) result$total_ss, numeric(1)), TASK_ORDER)
  list(
    task_results = task_results,
    task_total_ss = task_total_ss,
    high_level_r2 = high_level_r2,
    pattern_r2 = pattern_r2
  )
}

make_point_rows <- function(decomposition) {
  rows <- list()
  row_index <- 1L
  for (task in TASK_ORDER) {
    for (block in top_level_blocks) {
      rows[[row_index]] <- data.frame(
        key = paste("top_level", task, block, "", sep = "|"),
        task_id = task,
        level = "top_level",
        block = block,
        descriptor = NA_character_,
        estimate_task_r2_share_pct = 100 * decomposition$high_level_r2[task, block],
        n_environments = 10L,
        n_model_runs = 120L,
        stringsAsFactors = FALSE
      )
      row_index <- row_index + 1L
    }
    for (descriptor in pattern_descriptors) {
      rows[[row_index]] <- data.frame(
        key = paste("pattern_detail", task, "WaX pattern", descriptor, sep = "|"),
        task_id = task,
        level = "pattern_detail",
        block = "WaX pattern",
        descriptor = descriptor,
        estimate_task_r2_share_pct = 100 * decomposition$pattern_r2[task, descriptor],
        n_environments = 10L,
        n_model_runs = 120L,
        stringsAsFactors = FALSE
      )
      row_index <- row_index + 1L
    }
  }
  do.call(rbind, rows)
}

make_bootstrap_rows <- function(decomposition, replicate) {
  point_rows <- make_point_rows(decomposition)
  data.frame(
    key = point_rows$key,
    task_id = point_rows$task_id,
    replicate = as.integer(replicate),
    level = point_rows$level,
    block = point_rows$block,
    descriptor = point_rows$descriptor,
    task_r2_share_pct = point_rows$estimate_task_r2_share_pct,
    stringsAsFactors = FALSE
  )
}

point_decomposition <- compute_decomposition(raw_data)
point_rows <- make_point_rows(point_decomposition)

# Figure 2c is intentionally a separate pooled estimand. Check only that the
# reference table retains the same named high-level blocks; do not force the
# independent task-wise R2 allocations to reproduce pooled percentages.
main_figure_path <- file.path(repository_root, "Model_Results/v1/reference/Figure_2/source_data/Figure_2d.csv")
main_figure <- read.csv(main_figure_path, check.names = FALSE, stringsAsFactors = FALSE, fileEncoding = "UTF-8-BOM")
expected_main_blocks <- c("Task + model", names(blocks), "Residual")
if (!setequal(as.character(main_figure$block), expected_main_blocks)) {
  stop("Figure 2c reference blocks do not match the declared block contract")
}
if (abs(sum(main_figure$percent_total_variance) - 100) > 1e-8) stop("Figure 2c reference does not sum to 100%")

# Resample ten complete environment clusters within each task and retain all
# twelve model rows in every selected cluster. Rank-deficient resamples are
# allowed because QR fitted values define a valid least-squares projection even
# when a resample contains fewer unique environments than predictors.
set.seed(bootstrap_seed)
keys_by_task <- lapply(TASK_ORDER, function(task) unique(raw_data$environment_key[raw_data$task_id == task]))
names(keys_by_task) <- TASK_ORDER
bootstrap_rows_list <- vector("list", bootstrap_replicates)
accepted <- 0L
attempts <- 0L
rejected <- 0L
while (accepted < bootstrap_replicates) {
  attempts <- attempts + 1L
  sampled_keys <- unlist(lapply(TASK_ORDER, function(task) {
    sample(keys_by_task[[task]], size = length(keys_by_task[[task]]), replace = TRUE)
  }), use.names = FALSE)
  indices <- unlist(lapply(sampled_keys, function(key) which(raw_data$environment_key == key)), use.names = FALSE)
  sampled_data <- raw_data[indices, , drop = FALSE]
  decomposition <- tryCatch(compute_decomposition(sampled_data), error = function(error) NULL)
  if (is.null(decomposition)) {
    rejected <- rejected + 1L
    next
  }
  bootstrap_rows_list[[accepted + 1L]] <- make_bootstrap_rows(decomposition, accepted)
  accepted <- accepted + 1L
  if (accepted %% 100L == 0L || accepted == bootstrap_replicates) {
    cat(sprintf("bootstrap %d/%d (attempts=%d, rejected=%d)\n", accepted, bootstrap_replicates, attempts, rejected))
  }
}
bootstrap_rows <- do.call(rbind, bootstrap_rows_list)

ci_rows <- lapply(split(bootstrap_rows, bootstrap_rows$key), function(group) {
  data.frame(
    key = group$key[[1]],
    ci_low_task_r2_share_pct = as.numeric(quantile(group$task_r2_share_pct, 0.025, names = FALSE)),
    ci_high_task_r2_share_pct = as.numeric(quantile(group$task_r2_share_pct, 0.975, names = FALSE)),
    valid_replicates = nrow(group),
    stringsAsFactors = FALSE
  )
})
ci_table <- do.call(rbind, ci_rows)
point_with_ci <- merge(point_rows, ci_table, by = "key", sort = FALSE, all.x = TRUE)
point_with_ci <- point_with_ci[match(point_rows$key, point_with_ci$key), , drop = FALSE]

atomic_replace <- function(temporary, path, description) {
  if (file.exists(path)) unlink(path, force = TRUE)
  if (!file.rename(temporary, path)) {
    unlink(temporary)
    stop("Unable to move generated ", description, " into place: ", path)
  }
}
atomic_write_csv <- function(data, path) {
  temporary <- tempfile(pattern = paste0(".", basename(path), "."), tmpdir = dirname(path))
  write.csv(data, temporary, row.names = FALSE, na = "", fileEncoding = "UTF-8")
  atomic_replace(temporary, path, "CSV")
}
sha256_file <- function(path) {
  path <- normalizePath(path, winslash = "/", mustWork = TRUE)
  sha256sum <- Sys.which("sha256sum")
  if (nzchar(sha256sum)) {
    output <- system2(sha256sum, shQuote(path), stdout = TRUE, stderr = TRUE)
    if (length(output) >= 1L) {
      candidate <- strsplit(trimws(output[[1]]), "[[:space:]]+")[[1]][[1]]
      if (grepl("^[0-9A-Fa-f]{64}$", candidate)) return(tolower(candidate))
    }
  }
  certutil <- Sys.which("certutil")
  if (nzchar(certutil)) {
    output <- system2(certutil, c("-hashfile", shQuote(path), "SHA256"), stdout = TRUE, stderr = TRUE)
    ascii_output <- iconv(output, from = "", to = "ASCII//TRANSLIT", sub = "")
    matches <- trimws(ascii_output[grepl("^[0-9A-Fa-f]{64}$", trimws(ascii_output))])
    if (length(matches) >= 1L) return(tolower(matches[[1]]))
  }
  stop("Unable to compute SHA-256 for ", path)
}
json_escape <- function(value) {
  value <- as.character(value)
  value <- gsub("\\\\", "\\\\\\\\", value)
  value <- gsub('"', '\\\"', value, fixed = TRUE)
  value <- gsub("\r", "\\r", value, fixed = TRUE)
  value <- gsub("\n", "\\n", value, fixed = TRUE)
  value
}
json_quote <- function(value) paste0('"', json_escape(value), '"')
json_array_strings <- function(values) paste(json_quote(values), collapse = ", ")

# Add an explicit PNG pHYs chunk so file metadata records the requested 600 dpi.
add_png_resolution <- function(path, dpi = 600) {
  bytes <- readBin(path, what = "raw", n = file.info(path)$size)
  signature <- as.raw(c(137, 80, 78, 71, 13, 10, 26, 10))
  if (length(bytes) < 8L || !identical(bytes[1:8], signature)) stop("not a PNG: ", path)
  uint32_be <- function(value) {
    value <- as.double(value)
    as.raw(c(floor(value / 2^24) %% 256, floor(value / 2^16) %% 256, floor(value / 2^8) %% 256, value %% 256))
  }
  crc32 <- function(raw_values) {
    table <- integer(256)
    polynomial <- -306674912L
    for (i in 0:255) {
      value <- i
      for (j in 1:8) value <- if (bitwAnd(value, 1L) != 0L) bitwXor(bitwShiftR(value, 1L), polynomial) else bitwShiftR(value, 1L)
      table[i + 1L] <- value
    }
    crc <- -1L
    for (byte in as.integer(raw_values)) {
      index <- bitwAnd(bitwXor(crc, byte), 255L) + 1L
      crc <- bitwXor(bitwShiftR(crc, 8L), table[index])
    }
    result <- bitwNot(crc)
    if (result < 0L) result <- result + 2^32
    result
  }
  ppm <- round(as.double(dpi) / 0.0254)
  chunk_type <- charToRaw("pHYs")
  chunk_data <- c(uint32_be(ppm), uint32_be(ppm), as.raw(1L))
  chunk <- c(uint32_be(9), chunk_type, chunk_data, uint32_be(crc32(c(chunk_type, chunk_data))))
  position <- 9L
  ihdr_end <- NA_integer_
  iend_position <- NA_integer_
  while (position <= length(bytes) - 11L) {
    length_value <- sum(as.double(bytes[position:(position + 3L)]) * 256^(3:0))
    type <- rawToChar(bytes[(position + 4L):(position + 7L)])
    if (type == "pHYs") stop("PNG already contains pHYs: ", path)
    if (type == "IHDR") ihdr_end <- position + 12L + length_value - 1L
    if (type == "IEND") {
      iend_position <- position
      break
    }
    position <- position + 12L + length_value
  }
  if (is.na(ihdr_end) || is.na(iend_position)) stop("PNG IHDR/IEND chunk not found: ", path)
  # Place pHYs immediately after IHDR so common readers expose the DPI metadata.
  updated <- c(bytes[1:ihdr_end], chunk, bytes[(ihdr_end + 1L):length(bytes)])
  temporary <- tempfile(pattern = paste0(".", basename(path), "."), tmpdir = dirname(path), fileext = ".png")
  writeBin(updated, temporary)
  atomic_replace(temporary, path, "PNG resolution metadata")
}

atomic_write_csv(point_with_ci[point_with_ci$level == "top_level", setdiff(names(point_with_ci), "key"), drop = FALSE], file.path(output_dir, "Figure_S3a.csv"))
atomic_write_csv(point_with_ci[point_with_ci$level == "pattern_detail", setdiff(names(point_with_ci), "key"), drop = FALSE], file.path(output_dir, "Figure_S3a_pattern_detail.csv"))
atomic_write_csv(bootstrap_rows[, setdiff(names(bootstrap_rows), "key"), drop = FALSE], file.path(output_dir, "Figure_S3b.csv"))

