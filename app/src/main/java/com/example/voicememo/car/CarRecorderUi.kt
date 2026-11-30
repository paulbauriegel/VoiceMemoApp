package com.example.voicememo.car

import com.example.voicememo.recording.RecordingState

internal enum class CarRecorderAction(val label: String) {
    RECORD("Record"),
    STOP("Stop"),
    PAUSE("Pause"),
    RESUME("Resume"),
}

/** What the car screen shows; changes at most once per second while recording. */
internal data class CarRecorderUi(
    val status: String,
    val detail: String = "",
    val primaryAction: CarRecorderAction? = null,
    val secondaryAction: CarRecorderAction? = null,
    /** The microphone can only be switched between recordings. */
    val microphoneSwitchAllowed: Boolean = false,
)

internal fun RecordingState.toCarUi(): CarRecorderUi = when (this) {
    RecordingState.Idle -> CarRecorderUi(
        status = "Ready to record",
        primaryAction = CarRecorderAction.RECORD,
        microphoneSwitchAllowed = true,
    )

    RecordingState.Starting -> CarRecorderUi(status = "Starting…")

    is RecordingState.Recording -> CarRecorderUi(
        status = "Recording",
        detail = formatCarDuration(elapsedMillis),
        primaryAction = CarRecorderAction.STOP,
        secondaryAction = CarRecorderAction.PAUSE,
    )

    is RecordingState.Paused -> CarRecorderUi(
        status = if (interrupted) "Paused by another app" else "Paused",
        detail = formatCarDuration(elapsedMillis),
        primaryAction = CarRecorderAction.STOP,
        secondaryAction = CarRecorderAction.RESUME,
    )

    is RecordingState.Finalizing -> CarRecorderUi(
        status = "Saving…",
        detail = formatCarDuration(elapsedMillis),
    )

    is RecordingState.Completed -> CarRecorderUi(
        status = "Saved",
        detail = formatCarDuration(durationMillis),
        primaryAction = CarRecorderAction.RECORD,
        microphoneSwitchAllowed = true,
    )

    is RecordingState.Failed -> CarRecorderUi(
        status = "Recording failed",
        detail = message,
        primaryAction = CarRecorderAction.RECORD,
        microphoneSwitchAllowed = true,
    )
}

/** The entry of the media library that starts and stops a recording. */
internal data class CarRecordEntry(
    val title: String,
    val subtitle: String = "",
    /** Null while a recording is starting or being saved. */
    val action: CarRecorderAction? = null,
)

internal fun RecordingState.toCarRecordEntry(): CarRecordEntry {
    val ui = toCarUi()
    return when (ui.primaryAction) {
        CarRecorderAction.STOP -> CarRecordEntry("Stop recording", ui.status, CarRecorderAction.STOP)
        CarRecorderAction.RECORD -> CarRecordEntry(
            title = "Start recording",
            subtitle = when (this) {
                is RecordingState.Completed -> "Last recording saved"
                is RecordingState.Failed -> message
                else -> ""
            },
            action = CarRecorderAction.RECORD,
        )
        else -> CarRecordEntry(ui.status)
    }
}

internal fun formatCarDuration(millis: Long): String {
    val seconds = millis / 1_000L
    val hours = seconds / 3_600L
    val minutes = seconds % 3_600L / 60L
    return if (hours > 0L) {
        "%d:%02d:%02d".format(hours, minutes, seconds % 60L)
    } else {
        "%02d:%02d".format(minutes, seconds % 60L)
    }
}
