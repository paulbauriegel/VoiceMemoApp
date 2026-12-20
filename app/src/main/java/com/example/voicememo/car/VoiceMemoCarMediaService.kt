package com.example.voicememo.car

import android.content.pm.ApplicationInfo
import android.net.Uri
import androidx.annotation.OptIn
import androidx.media3.common.AudioAttributes
import androidx.media3.common.C
import androidx.media3.common.MediaItem
import androidx.media3.common.MediaMetadata
import androidx.media3.common.util.UnstableApi
import androidx.media3.exoplayer.ExoPlayer
import androidx.media3.session.LibraryResult
import androidx.media3.session.MediaLibraryService
import androidx.media3.session.MediaSession
import androidx.media3.session.SessionError
import com.example.voicememo.VoiceMemoApplication
import com.example.voicememo.data.MemoRepository
import com.example.voicememo.recording.RecorderController
import com.google.common.collect.ImmutableList
import com.google.common.util.concurrent.Futures
import com.google.common.util.concurrent.ListenableFuture
import com.google.common.util.concurrent.SettableFuture
import java.io.File
import java.text.DateFormat
import java.util.Date
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.drop
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.launch

/**
 * Android Auto media mode: the recordings as a media library whose first
 * entry starts and stops a recording.
 *
 * Only neutral labels (date and length) leave the app; memo titles and
 * transcripts are never put into the library.
 */
@OptIn(UnstableApi::class)
class VoiceMemoCarMediaService : MediaLibraryService() {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private var player: ExoPlayer? = null
    private var session: MediaLibrarySession? = null

    override fun onCreate() {
        super.onCreate()
        val container = (application as VoiceMemoApplication).container
        val recorder = container.recorderController
        val newPlayer = ExoPlayer.Builder(this)
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(C.USAGE_MEDIA)
                    .setContentType(C.AUDIO_CONTENT_TYPE_SPEECH)
                    .build(),
                /* handleAudioFocus = */ true,
            )
            .setHandleAudioBecomingNoisy(true)
            .build()
        val newSession = MediaLibrarySession.Builder(
            this,
            newPlayer,
            LibraryCallback(recorder, container.memoRepository),
        ).build()
        player = newPlayer
        session = newSession

        // The record entry changes its label, and a saved recording joins the list.
        scope.launch {
            recorder.state
                .map { it.toCarRecordEntry() }
                .distinctUntilChanged()
                .drop(1)
                .collect { newSession.notifyChildrenChanged(ROOT_ID, RECENT_MEMO_LIMIT + 1, null) }
        }
    }

    override fun onGetSession(controllerInfo: MediaSession.ControllerInfo): MediaLibrarySession? = session

    override fun onDestroy() {
        scope.cancel()
        session?.release()
        session = null
        player?.release()
        player = null
        super.onDestroy()
    }

    private inner class LibraryCallback(
        private val recorder: RecorderController,
        private val repository: MemoRepository,
    ) : MediaLibrarySession.Callback {
        override fun onConnect(
            session: MediaSession,
            controller: MediaSession.ControllerInfo,
        ): MediaSession.ConnectionResult {
            val allowed = controller.packageName == packageName ||
                session.isMediaNotificationController(controller) ||
                session.isAutoCompanionController(controller) ||
                session.isAutomotiveController(controller) ||
                isDebugCarHost(controller)
            return if (allowed) {
                super.onConnect(session, controller)
            } else {
                // Other apps on the phone must not browse the recordings.
                MediaSession.ConnectionResult.reject()
            }
        }

        /** AARE, an open-source Android Auto replacement, in debuggable builds only. */
        private fun isDebugCarHost(controller: MediaSession.ControllerInfo): Boolean =
            applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE != 0 &&
                controller.packageName == AARE_PACKAGE

        override fun onGetLibraryRoot(
            session: MediaLibrarySession,
            browser: MediaSession.ControllerInfo,
            params: LibraryParams?,
        ): ListenableFuture<LibraryResult<MediaItem>> =
            Futures.immediateFuture(LibraryResult.ofItem(rootItem(), params))

        override fun onGetChildren(
            session: MediaLibrarySession,
            browser: MediaSession.ControllerInfo,
            parentId: String,
            page: Int,
            pageSize: Int,
            params: LibraryParams?,
        ): ListenableFuture<LibraryResult<ImmutableList<MediaItem>>> {
            if (parentId != ROOT_ID) {
                return Futures.immediateFuture(LibraryResult.ofError(SessionError.ERROR_BAD_VALUE))
            }
            return future {
                val items = listOf(recordItem()) + recentMemoItems()
                val pageItems = items.drop(page * pageSize).take(pageSize)
                LibraryResult.ofItemList(ImmutableList.copyOf(pageItems), params)
            }
        }

        override fun onGetItem(
            session: MediaLibrarySession,
            browser: MediaSession.ControllerInfo,
            mediaId: String,
        ): ListenableFuture<LibraryResult<MediaItem>> = future {
            val item = when (mediaId) {
                ROOT_ID -> rootItem()
                RECORD_ID -> recordItem()
                else -> playableMemo(mediaId)
            }
            if (item != null) {
                LibraryResult.ofItem(item, null)
            } else {
                LibraryResult.ofError(SessionError.ERROR_BAD_VALUE)
            }
        }

        override fun onSetMediaItems(
            mediaSession: MediaSession,
            controller: MediaSession.ControllerInfo,
            mediaItems: MutableList<MediaItem>,
            startIndex: Int,
            startPositionMs: Long,
        ): ListenableFuture<MediaSession.MediaItemsWithStartPosition> {
            if (mediaItems.any { it.mediaId == RECORD_ID }) {
                toggleRecording()
                // Nothing to play: recording and playback exclude each other.
                return Futures.immediateFuture(
                    MediaSession.MediaItemsWithStartPosition(emptyList(), C.INDEX_UNSET, C.TIME_UNSET),
                )
            }
            return super.onSetMediaItems(mediaSession, controller, mediaItems, startIndex, startPositionMs)
        }

        override fun onAddMediaItems(
            mediaSession: MediaSession,
            controller: MediaSession.ControllerInfo,
            mediaItems: MutableList<MediaItem>,
        ): ListenableFuture<MutableList<MediaItem>> = future {
            mediaItems.mapNotNull { playableMemo(it.mediaId) }.toMutableList()
        }

        private fun toggleRecording() {
            when (recorder.state.value.toCarRecordEntry().action) {
                CarRecorderAction.RECORD -> runCatching { recorder.start() }
                CarRecorderAction.STOP -> recorder.stop()
                else -> Unit
            }
        }

        private fun recordItem(): MediaItem {
            val entry = recorder.state.value.toCarRecordEntry()
            return MediaItem.Builder()
                .setMediaId(RECORD_ID)
                .setMediaMetadata(
                    MediaMetadata.Builder()
                        .setTitle(entry.title)
                        .setSubtitle(entry.subtitle.ifEmpty { null })
                        .setIsBrowsable(false)
                        .setIsPlayable(true)
                        .build(),
                )
                .build()
        }

        private suspend fun recentMemoItems(): List<MediaItem> =
            repository.observeLibrary().first()
                .sortedByDescending { it.createdAtMillis }
                .take(RECENT_MEMO_LIMIT)
                .map { memoItem(it.id, it.createdAtMillis, it.durationMillis, audioPath = null) }

        private suspend fun playableMemo(mediaId: String): MediaItem? {
            if (!mediaId.startsWith(MEMO_ID_PREFIX)) return null
            val memo = repository.getMemo(mediaId.removePrefix(MEMO_ID_PREFIX)) ?: return null
            if (!File(memo.audioPath).isFile) return null
            return memoItem(memo.id, memo.createdAtMillis, memo.durationMillis, memo.audioPath)
        }

        private fun memoItem(
            memoId: String,
            createdAtMillis: Long,
            durationMillis: Long,
            audioPath: String?,
        ): MediaItem = MediaItem.Builder()
            .setMediaId(MEMO_ID_PREFIX + memoId)
            .apply { if (audioPath != null) setUri(Uri.fromFile(File(audioPath))) }
            .setMediaMetadata(
                MediaMetadata.Builder()
                    .setTitle(
                        DateFormat.getDateTimeInstance(DateFormat.MEDIUM, DateFormat.SHORT)
                            .format(Date(createdAtMillis)),
                    )
                    .setSubtitle(formatCarDuration(durationMillis))
                    .setIsBrowsable(false)
                    .setIsPlayable(true)
                    .build(),
            )
            .build()

        private fun rootItem(): MediaItem = MediaItem.Builder()
            .setMediaId(ROOT_ID)
            .setMediaMetadata(
                MediaMetadata.Builder()
                    .setIsBrowsable(true)
                    .setIsPlayable(false)
                    .build(),
            )
            .build()

        private fun <T : Any> future(block: suspend () -> T): ListenableFuture<T> {
            val result = SettableFuture.create<T>()
            scope.launch {
                runCatching { block() }
                    .onSuccess(result::set)
                    .onFailure(result::setException)
            }
            return result
        }
    }

    private companion object {
        const val ROOT_ID = "root"
        const val RECORD_ID = "record"
        const val MEMO_ID_PREFIX = "memo:"
        const val RECENT_MEMO_LIMIT = 30
        const val AARE_PACKAGE = "net.prototux.aare"
    }
}
