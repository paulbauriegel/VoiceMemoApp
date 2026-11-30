package com.example.voicememo.recording

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

class Pcm16ByteAssemblerTest {
    @Test
    fun decodesLittleEndianSamples() {
        val samples = ShortArray(2)

        val count = Pcm16ByteAssembler().assemble(
            byteArrayOf(0x34, 0x12, 0xFF.toByte(), 0xFF.toByte()),
            4,
            samples,
        )

        assertEquals(2, count)
        assertArrayEquals(shortArrayOf(0x1234, -1), samples)
    }

    @Test
    fun carriesSplitSampleIntoNextRead() {
        val assembler = Pcm16ByteAssembler()
        val samples = ShortArray(3)

        val first = assembler.assemble(byteArrayOf(0x34, 0x12, 0x78), 3, samples)
        val second = assembler.assemble(byteArrayOf(0x56, 0x01, 0x80.toByte()), 3, samples, first)

        assertEquals(1, first)
        assertEquals(2, second)
        assertArrayEquals(shortArrayOf(0x1234, 0x5678, 0x8001.toShort()), samples)
    }

    @Test
    fun resetDropsHalfSample() {
        val assembler = Pcm16ByteAssembler()
        val samples = ShortArray(1)
        assembler.assemble(byteArrayOf(0x34), 1, samples)

        assembler.reset()

        assertEquals(1, assembler.assemble(byteArrayOf(0x02, 0x01), 2, samples))
        assertArrayEquals(shortArrayOf(0x0102), samples)
    }
}
