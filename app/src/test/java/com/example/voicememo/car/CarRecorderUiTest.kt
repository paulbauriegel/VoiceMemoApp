package com.example.voicememo.car

import com.example.voicememo.recording.RecordingState
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class CarRecorderUiTest {
    @Test
    fun idleOffersRecordAndMicrophoneSwitch() {
        val ui = RecordingState.Idle.toCarUi()

        assertEquals(CarRecorderAction.RECORD, ui.primaryAction)
        assertNull(ui.secondaryAction)
        assertTrue(ui.microphoneSwitchAllowed)
    }

    @Test
    fun recordingOffersStopAndPauseAndLocksMicrophone() {
        val ui = RecordingState.Recording("memo", 151_900L, emptyList()).toCarUi()

        assertEquals("02:31", ui.detail)
        assertEquals(CarRecorderAction.STOP, ui.primaryAction)
        assertEquals(CarRecorderAction.PAUSE, ui.secondaryAction)
        assertFalse(ui.microphoneSwitchAllowed)
    }

    @Test
    fun recordingScreenChangesOnlyOncePerSecond() {
        val first = RecordingState.Recording("memo", 5_000L, emptyList()).toCarUi()
        val sameSecond = RecordingState.Recording("memo", 5_900L, emptyList()).toCarUi()

        assertEquals(first, sameSecond)
    }

    @Test
    fun pausedOffersResume() {
        val ui = RecordingState.Paused("memo", 1_000L, emptyList(), interrupted = false).toCarUi()

        assertEquals(CarRecorderAction.STOP, ui.primaryAction)
        assertEquals(CarRecorderAction.RESUME, ui.secondaryAction)
    }

    @Test
    fun savingOffersNoActions() {
        val ui = RecordingState.Finalizing("memo", 1_000L).toCarUi()

        assertNull(ui.primaryAction)
        assertNull(ui.secondaryAction)
    }

    @Test
    fun failureShowsMessageAndOffersRecord() {
        val ui = RecordingState.Failed(memoId = null, message = "No microphone").toCarUi()

        assertEquals("No microphone", ui.detail)
        assertEquals(CarRecorderAction.RECORD, ui.primaryAction)
    }

    @Test
    fun recordEntryTogglesWithRecordingState() {
        val idle = RecordingState.Idle.toCarRecordEntry()
        val recording = RecordingState.Recording("memo", 5_000L, emptyList()).toCarRecordEntry()
        val saving = RecordingState.Finalizing("memo", 5_000L).toCarRecordEntry()

        assertEquals(CarRecordEntry("Start recording", "", CarRecorderAction.RECORD), idle)
        assertEquals(CarRecordEntry("Stop recording", "Recording", CarRecorderAction.STOP), recording)
        assertEquals(CarRecordEntry("Saving…"), saving)
    }

    @Test
    fun recordEntryStaysTheSameWhileTimeAdvances() {
        val early = RecordingState.Recording("memo", 5_000L, emptyList()).toCarRecordEntry()
        val later = RecordingState.Recording("memo", 65_000L, emptyList()).toCarRecordEntry()

        assertEquals(early, later)
    }

    @Test
    fun recordEntryShowsFailure() {
        val entry = RecordingState.Failed(memoId = null, message = "No microphone").toCarRecordEntry()

        assertEquals(CarRecordEntry("Start recording", "No microphone", CarRecorderAction.RECORD), entry)
    }

    @Test
    fun longRecordingsShowHours() {
        assertEquals("1:02:03", formatCarDuration(3_723_000L))
    }
}
