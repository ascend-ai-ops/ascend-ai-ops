native.so:     file format elf64-littleaarch64


Disassembly of section .init:

0000000000000490 <_init>:
 490:   d503201f        nop
 494:   a9bf7bfd        stp     x29, x30, [sp, #-16]!
 498:   910003fd        mov     x29, sp
 49c:   94000019        bl      500 <call_weak_fn>
 4a0:   a8c17bfd        ldp     x29, x30, [sp], #16
 4a4:   d65f03c0        ret

Disassembly of section .plt:

00000000000004b0 <.plt>:
 4b0:   a9bf7bf0        stp     x16, x30, [sp, #-16]!
 4b4:   f00000f0        adrp    x16, 1f000 <__FRAME_END__+0x1e47c>
 4b8:   f947fe11        ldr     x17, [x16, #4088]
 4bc:   913fe210        add     x16, x16, #0xff8
 4c0:   d61f0220        br      x17
 4c4:   d503201f        nop
 4c8:   d503201f        nop
 4cc:   d503201f        nop

00000000000004d0 <__gmon_start__@plt>:
 4d0:   90000110        adrp    x16, 20000 <__gmon_start__@Base>
 4d4:   f9400211        ldr     x17, [x16]
 4d8:   91000210        add     x16, x16, #0x0
 4dc:   d61f0220        br      x17

00000000000004e0 <__cxa_finalize@plt>:
 4e0:   90000110        adrp    x16, 20000 <__gmon_start__@Base>
 4e4:   f9400611        ldr     x17, [x16, #8]
 4e8:   91002210        add     x16, x16, #0x8
 4ec:   d61f0220        br      x17

00000000000004f0 <expf@plt>:
 4f0:   90000110        adrp    x16, 20000 <__gmon_start__@Base>
 4f4:   f9400a11        ldr     x17, [x16, #16]
 4f8:   91004210        add     x16, x16, #0x10
 4fc:   d61f0220        br      x17

Disassembly of section .text:

0000000000000500 <call_weak_fn>:
 500:   f00000e0        adrp    x0, 1f000 <__FRAME_END__+0x1e47c>
 504:   f947e400        ldr     x0, [x0, #4040]
 508:   b4000040        cbz     x0, 510 <call_weak_fn+0x10>
 50c:   17fffff1        b       4d0 <__gmon_start__@plt>
 510:   d65f03c0        ret
 514:   d503201f        nop
 518:   d503201f        nop
 51c:   d503201f        nop

0000000000000520 <deregister_tm_clones>:
 520:   90000100        adrp    x0, 20000 <__gmon_start__@Base>
 524:   91008000        add     x0, x0, #0x20
 528:   90000101        adrp    x1, 20000 <__gmon_start__@Base>
 52c:   91008021        add     x1, x1, #0x20
 530:   eb00003f        cmp     x1, x0
 534:   540000c0        b.eq    54c <deregister_tm_clones+0x2c>  // b.none
 538:   f00000e1        adrp    x1, 1f000 <__FRAME_END__+0x1e47c>
 53c:   f947e821        ldr     x1, [x1, #4048]
 540:   b4000061        cbz     x1, 54c <deregister_tm_clones+0x2c>
 544:   aa0103f0        mov     x16, x1
 548:   d61f0200        br      x16
 54c:   d65f03c0        ret

0000000000000550 <register_tm_clones>:
 550:   90000100        adrp    x0, 20000 <__gmon_start__@Base>
 554:   91008000        add     x0, x0, #0x20
 558:   90000101        adrp    x1, 20000 <__gmon_start__@Base>
 55c:   91008021        add     x1, x1, #0x20
 560:   cb000021        sub     x1, x1, x0
 564:   d37ffc22        lsr     x2, x1, #63
 568:   8b810c41        add     x1, x2, x1, asr #3
 56c:   9341fc21        asr     x1, x1, #1
 570:   b40000c1        cbz     x1, 588 <register_tm_clones+0x38>
 574:   f00000e2        adrp    x2, 1f000 <__FRAME_END__+0x1e47c>
 578:   f947f042        ldr     x2, [x2, #4064]
 57c:   b4000062        cbz     x2, 588 <register_tm_clones+0x38>
 580:   aa0203f0        mov     x16, x2
 584:   d61f0200        br      x16
 588:   d65f03c0        ret
 58c:   d503201f        nop

0000000000000590 <__do_global_dtors_aux>:
 590:   d503233f        paciasp
 594:   a9be7bfd        stp     x29, x30, [sp, #-32]!
 598:   910003fd        mov     x29, sp
 59c:   f9000bf3        str     x19, [sp, #16]
 5a0:   90000113        adrp    x19, 20000 <__gmon_start__@Base>
 5a4:   39408260        ldrb    w0, [x19, #32]
 5a8:   37000140        tbnz    w0, #0, 5d0 <__do_global_dtors_aux+0x40>
 5ac:   f00000e0        adrp    x0, 1f000 <__FRAME_END__+0x1e47c>
 5b0:   f947ec00        ldr     x0, [x0, #4056]
 5b4:   b4000080        cbz     x0, 5c4 <__do_global_dtors_aux+0x34>
 5b8:   90000100        adrp    x0, 20000 <__gmon_start__@Base>
 5bc:   f9400c00        ldr     x0, [x0, #24]
 5c0:   97ffffc8        bl      4e0 <__cxa_finalize@plt>
 5c4:   97ffffd7        bl      520 <deregister_tm_clones>
 5c8:   52800020        mov     w0, #0x1                        // #1
 5cc:   39008260        strb    w0, [x19, #32]
 5d0:   f9400bf3        ldr     x19, [sp, #16]
 5d4:   a8c27bfd        ldp     x29, x30, [sp], #32
 5d8:   d50323bf        autiasp
 5dc:   d65f03c0        ret

00000000000005e0 <frame_dummy>:
 5e0:   d503245f        bti     c
 5e4:   17ffffdb        b       550 <register_tm_clones>
 5e8:   d503201f        nop
 5ec:   d503201f        nop

00000000000005f0 <project>:
 5f0:   f100001f        cmp     x0, #0x0
 5f4:   fa401824        ccmp    x1, #0x0, #0x4, ne      // ne = any
 5f8:   540012c0        b.eq    850 <project+0x260>  // b.none
 5fc:   a9b87bfd        stp     x29, x30, [sp, #-128]!
 600:   910003fd        mov     x29, sp
 604:   f100007f        cmp     x3, #0x0
 608:   a90153f3        stp     x19, x20, [sp, #16]
 60c:   aa0003f3        mov     x19, x0
 610:   52800020        mov     w0, #0x1                        // #1
 614:   a9025bf5        stp     x21, x22, [sp, #32]
 618:   a90363f7        stp     x23, x24, [sp, #48]
 61c:   aa0203f5        mov     x21, x2
 620:   aa0303f8        mov     x24, x3
 624:   2a0403e2        mov     w2, w4
 628:   7a401082        ccmp    w4, w0, #0x2, ne        // ne = any
 62c:   54001088        b.hi    83c <project+0x24c>  // b.pmore
 630:   f10002bf        cmp     x21, #0x0
 634:   4a000083        eor     w3, w4, w0
 638:   1a9f17e4        cset    w4, eq  // eq = none
 63c:   6a04007f        tst     w3, w4
 640:   54000fe1        b.ne    83c <project+0x24c>  // b.any
 644:   a9046bf9        stp     x25, x26, [sp, #64]
 648:   6d0627e8        stp     d8, d9, [sp, #96]
 64c:   34001062        cbz     w2, 858 <project+0x268>
 650:   d2a05a15        mov     x21, #0x2d00000                 // #47185920
 654:   d2a0b41a        mov     x26, #0x5a00000                 // #94371840
 658:   1e2e1008        fmov    s8, #1.000000000000000000e+00
 65c:   91004036        add     x22, x1, #0x10
 660:   910042a2        add     x2, x21, #0x10
 664:   8b1a0020        add     x0, x1, x26
 668:   8b150035        add     x21, x1, x21
 66c:   a90573fb        stp     x27, x28, [sp, #80]
 670:   91004274        add     x20, x19, #0x10
 674:   8b02003b        add     x27, x1, x2
 678:   d2828017        mov     x23, #0x1400                    // #5120
 67c:   f9003fe0        str     x0, [sp, #120]
 680:   52aff01a        mov     w26, #0x7f800000                // #2139095040
 684:   528ffff9        mov     w25, #0x7fff                    // #32767
 688:   4f000412        movi    v18.4s, #0x0
 68c:   929fffe0        mov     x0, #0xffffffffffff0000         // #-65536
 690:   f2bfa600        movk    x0, #0xfd30, lsl #16
 694:   4eb21e53        mov     v19.16b, v18.16b
 698:   4eb21e56        mov     v22.16b, v18.16b
 69c:   8b0002a1        add     x1, x21, x0
 6a0:   d2800000        mov     x0, #0x0                        // #0
 6a4:   4eb21e54        mov     v20.16b, v18.16b
 6a8:   4eb21e55        mov     v21.16b, v18.16b
 6ac:   4eb21e50        mov     v16.16b, v18.16b
 6b0:   4eb21e57        mov     v23.16b, v18.16b
 6b4:   4eb21e51        mov     v17.16b, v18.16b
 6b8:   3ce06a61        ldr     q1, [x19, x0]
 6bc:   3ce06825        ldr     q5, [x1, x0]
 6c0:   3ce06aa4        ldr     q4, [x21, x0]
 6c4:   3ce06a80        ldr     q0, [x20, x0]
 6c8:   3ce06ac3        ldr     q3, [x22, x0]
 6cc:   3ce06b62        ldr     q2, [x27, x0]
 6d0:   91008000        add     x0, x0, #0x20
 6d4:   2f10a427        uxtl    v7.4s, v1.4h
 6d8:   2f10a4bb        uxtl    v27.4s, v5.4h
 6dc:   2f10a49a        uxtl    v26.4s, v4.4h
 6e0:   6f10a421        uxtl2   v1.4s, v1.8h
 6e4:   6f10a4a5        uxtl2   v5.4s, v5.8h
 6e8:   6f10a484        uxtl2   v4.4s, v4.8h
 6ec:   2f10a406        uxtl    v6.4s, v0.4h
 6f0:   4f305421        shl     v1.4s, v1.4s, #16
 6f4:   2f10a479        uxtl    v25.4s, v3.4h
 6f8:   2f10a458        uxtl    v24.4s, v2.4h
 6fc:   4f3054a5        shl     v5.4s, v5.4s, #16
 700:   6f10a400        uxtl2   v0.4s, v0.8h
 704:   6f10a463        uxtl2   v3.4s, v3.8h
 708:   6f10a442        uxtl2   v2.4s, v2.8h
 70c:   4f305484        shl     v4.4s, v4.4s, #16
 710:   4e25cc37        fmla    v23.4s, v1.4s, v5.4s
 714:   4f3054e7        shl     v7.4s, v7.4s, #16
 718:   4f3054c6        shl     v6.4s, v6.4s, #16
 71c:   4f305400        shl     v0.4s, v0.4s, #16
 720:   4f30577b        shl     v27.4s, v27.4s, #16
 724:   4e24cc35        fmla    v21.4s, v1.4s, v4.4s
 728:   4f30575a        shl     v26.4s, v26.4s, #16
 72c:   4f305725        shl     v5.4s, v25.4s, #16
 730:   4f305463        shl     v3.4s, v3.4s, #16
 734:   4f305701        shl     v1.4s, v24.4s, #16
 738:   4e3bccf1        fmla    v17.4s, v7.4s, v27.4s
 73c:   4f305442        shl     v2.4s, v2.4s, #16
 740:   4e3accf0        fmla    v16.4s, v7.4s, v26.4s
 744:   4e25ccd4        fmla    v20.4s, v6.4s, v5.4s
 748:   4e23cc16        fmla    v22.4s, v0.4s, v3.4s
 74c:   4e21ccd3        fmla    v19.4s, v6.4s, v1.4s
 750:   4e22cc12        fmla    v18.4s, v0.4s, v2.4s
 754:   eb17001f        cmp     x0, x23
 758:   54fffb01        b.ne    6b8 <project+0xc8>  // b.any
 75c:   4e37d620        fadd    v0.4s, v17.4s, v23.4s
 760:   4e36d694        fadd    v20.4s, v20.4s, v22.4s
 764:   4e34d400        fadd    v0.4s, v0.4s, v20.4s
 768:   6e20d400        faddp   v0.4s, v0.4s, v0.4s
 76c:   5e0c0401        mov     s1, v0.s[1]
 770:   1e202820        fadd    s0, s1, s0
 774:   1e260000        fmov    w0, s0
 778:   12007801        and     w1, w0, #0x7fffffff
 77c:   6b1a003f        cmp     w1, w26
 780:   54001408        b.hi    a00 <project+0x410>  // b.pmore
 784:   0b190001        add     w1, w0, w25
 788:   d3504000        ubfx    x0, x0, #16, #1
 78c:   0b010000        add     w0, w0, w1
 790:   53107c00        lsr     w0, w0, #16
 794:   4e35d600        fadd    v0.4s, v16.4s, v21.4s
 798:   4e32d673        fadd    v19.4s, v19.4s, v18.4s
 79c:   4e33d400        fadd    v0.4s, v0.4s, v19.4s
 7a0:   6e20d400        faddp   v0.4s, v0.4s, v0.4s
 7a4:   5e0c0401        mov     s1, v0.s[1]
 7a8:   1e202820        fadd    s0, s1, s0
 7ac:   1e260001        fmov    w1, s0
 7b0:   12007824        and     w4, w1, #0x7fffffff
 7b4:   6b1a009f        cmp     w4, w26
 7b8:   540011e8        b.hi    9f4 <project+0x404>  // b.pmore
 7bc:   0b190024        add     w4, w1, w25
 7c0:   d350403c        ubfx    x28, x1, #16, #1
 7c4:   0b04039c        add     w28, w28, w4
 7c8:   53107f9c        lsr     w28, w28, #16
 7cc:   1e270000        fmov    s0, w0
 7d0:   0f305409        shl     v9.2s, v0.2s, #16
 7d4:   1e214120        fneg    s0, s9
 7d8:   97ffff46        bl      4f0 <expf@plt>
 7dc:   1e282800        fadd    s0, s0, s8
 7e0:   1e270381        fmov    s1, w28
 7e4:   0f305421        shl     v1.2s, v1.2s, #16
 7e8:   1e201929        fdiv    s9, s9, s0
 7ec:   1e210920        fmul    s0, s9, s1
 7f0:   1e260000        fmov    w0, s0
 7f4:   12007801        and     w1, w0, #0x7fffffff
 7f8:   6b1a003f        cmp     w1, w26
 7fc:   54000e68        b.hi    9c8 <project+0x3d8>  // b.pmore
 800:   0b190001        add     w1, w0, w25
 804:   d3504000        ubfx    x0, x0, #16, #1
 808:   8b1702b5        add     x21, x21, x23
 80c:   8b1702d6        add     x22, x22, x23
 810:   0b010000        add     w0, w0, w1
 814:   53107c00        lsr     w0, w0, #16
 818:   78002700        strh    w0, [x24], #2
 81c:   8b17037b        add     x27, x27, x23
 820:   f9403fe0        ldr     x0, [sp, #120]
 824:   eb0002bf        cmp     x21, x0
 828:   54fff301        b.ne    688 <project+0x98>  // b.any
 82c:   a94573fb        ldp     x27, x28, [sp, #80]
 830:   6d4627e8        ldp     d8, d9, [sp, #96]
 834:   52800000        mov     w0, #0x0                        // #0
 838:   a9446bf9        ldp     x25, x26, [sp, #64]
 83c:   a94153f3        ldp     x19, x20, [sp, #16]
 840:   a9425bf5        ldp     x21, x22, [sp, #32]
 844:   a94363f7        ldp     x23, x24, [sp, #48]
 848:   a8c87bfd        ldp     x29, x30, [sp], #128
 84c:   d65f03c0        ret
 850:   52800020        mov     w0, #0x1                        // #1
 854:   d65f03c0        ret
 858:   d2800200        mov     x0, #0x10                       // #16
 85c:   91004022        add     x2, x1, #0x10
 860:   aa1503e5        mov     x5, x21
 864:   f2a0b400        movk    x0, #0x5a0, lsl #16
 868:   91004274        add     x20, x19, #0x10
 86c:   d2828003        mov     x3, #0x1400                     // #5120
 870:   8b000021        add     x1, x1, x0
 874:   52aff006        mov     w6, #0x7f800000                 // #2139095040
 878:   528fffe7        mov     w7, #0x7fff                     // #32767
 87c:   d503201f        nop
 880:   4f000410        movi    v16.4s, #0x0
 884:   d1004044        sub     x4, x2, #0x10
 888:   d2800000        mov     x0, #0x0                        // #0
 88c:   4eb01e11        mov     v17.16b, v16.16b
 890:   4eb01e12        mov     v18.16b, v16.16b
 894:   4eb01e08        mov     v8.16b, v16.16b
 898:   3ce06a63        ldr     q3, [x19, x0]
 89c:   3ce06882        ldr     q2, [x4, x0]
 8a0:   3ce06a81        ldr     q1, [x20, x0]
 8a4:   3ce06840        ldr     q0, [x2, x0]
 8a8:   91008000        add     x0, x0, #0x20
 8ac:   2f10a467        uxtl    v7.4s, v3.4h
 8b0:   2f10a446        uxtl    v6.4s, v2.4h
 8b4:   2f10a425        uxtl    v5.4s, v1.4h
 8b8:   2f10a404        uxtl    v4.4s, v0.4h
 8bc:   6f10a463        uxtl2   v3.4s, v3.8h
 8c0:   6f10a442        uxtl2   v2.4s, v2.8h
 8c4:   6f10a421        uxtl2   v1.4s, v1.8h
 8c8:   6f10a400        uxtl2   v0.4s, v0.8h
 8cc:   4f3054e7        shl     v7.4s, v7.4s, #16
 8d0:   4f305463        shl     v3.4s, v3.4s, #16
 8d4:   4f3054c6        shl     v6.4s, v6.4s, #16
 8d8:   4f305442        shl     v2.4s, v2.4s, #16
 8dc:   4f3054a5        shl     v5.4s, v5.4s, #16
 8e0:   4f305421        shl     v1.4s, v1.4s, #16
 8e4:   4f305484        shl     v4.4s, v4.4s, #16
 8e8:   4e26cce8        fmla    v8.4s, v7.4s, v6.4s
 8ec:   4f305400        shl     v0.4s, v0.4s, #16
 8f0:   4e22cc72        fmla    v18.4s, v3.4s, v2.4s
 8f4:   4e24ccb1        fmla    v17.4s, v5.4s, v4.4s
 8f8:   4e20cc30        fmla    v16.4s, v1.4s, v0.4s
 8fc:   eb03001f        cmp     x0, x3
 900:   54fffcc1        b.ne    898 <project+0x2a8>  // b.any
 904:   4e32d500        fadd    v0.4s, v8.4s, v18.4s
 908:   4e30d631        fadd    v17.4s, v17.4s, v16.4s
 90c:   4e31d400        fadd    v0.4s, v0.4s, v17.4s
 910:   6e20d400        faddp   v0.4s, v0.4s, v0.4s
 914:   5e0c0401        mov     s1, v0.s[1]
 918:   1e202820        fadd    s0, s1, s0
 91c:   1e260000        fmov    w0, s0
 920:   12007804        and     w4, w0, #0x7fffffff
 924:   6b06009f        cmp     w4, w6
 928:   54000808        b.hi    a28 <project+0x438>  // b.pmore
 92c:   0b070004        add     w4, w0, w7
 930:   8b030042        add     x2, x2, x3
 934:   d3504000        ubfx    x0, x0, #16, #1
 938:   0b040000        add     w0, w0, w4
 93c:   53107c00        lsr     w0, w0, #16
 940:   780024a0        strh    w0, [x5], #2
 944:   eb01005f        cmp     x2, x1
 948:   54fff9c1        b.ne    880 <project+0x290>  // b.any
 94c:   d2890000        mov     x0, #0x4800                     // #18432
 950:   1e2e1009        fmov    s9, #1.000000000000000000e+00
 954:   d2800019        mov     x25, #0x0                       // #0
 958:   d2890017        mov     x23, #0x4800                    // #18432
 95c:   8b0002b6        add     x22, x21, x0
 960:   52aff014        mov     w20, #0x7f800000                // #2139095040
 964:   528ffff3        mov     w19, #0x7fff                    // #32767
 968:   78796aa0        ldrh    w0, [x21, x25]
 96c:   78796ada        ldrh    w26, [x22, x25]
 970:   1e270000        fmov    s0, w0
 974:   0f305408        shl     v8.2s, v0.2s, #16
 978:   1e214100        fneg    s0, s8
 97c:   97fffedd        bl      4f0 <expf@plt>
 980:   1e292800        fadd    s0, s0, s9
 984:   1e270341        fmov    s1, w26
 988:   0f305421        shl     v1.2s, v1.2s, #16
 98c:   1e201908        fdiv    s8, s8, s0
 990:   1e210900        fmul    s0, s8, s1
 994:   1e260000        fmov    w0, s0
 998:   0b130003        add     w3, w0, w19
 99c:   12007802        and     w2, w0, #0x7fffffff
 9a0:   d3504001        ubfx    x1, x0, #16, #1
 9a4:   0b030021        add     w1, w1, w3
 9a8:   53107c21        lsr     w1, w1, #16
 9ac:   6b14005f        cmp     w2, w20
 9b0:   540002e8        b.hi    a0c <project+0x41c>  // b.pmore
 9b4:   78396b01        strh    w1, [x24, x25]
 9b8:   91000b39        add     x25, x25, #0x2
 9bc:   eb17033f        cmp     x25, x23
 9c0:   54fffd41        b.ne    968 <project+0x378>  // b.any
 9c4:   17ffff9b        b       830 <project+0x240>
 9c8:   53107c00        lsr     w0, w0, #16
 9cc:   321a0000        orr     w0, w0, #0x40
 9d0:   8b1702b5        add     x21, x21, x23
 9d4:   8b1702d6        add     x22, x22, x23
 9d8:   78002700        strh    w0, [x24], #2
 9dc:   f9403fe0        ldr     x0, [sp, #120]
 9e0:   8b17037b        add     x27, x27, x23
 9e4:   eb15001f        cmp     x0, x21
 9e8:   54ffe501        b.ne    688 <project+0x98>  // b.any
 9ec:   a94573fb        ldp     x27, x28, [sp, #80]
 9f0:   17ffff90        b       830 <project+0x240>
 9f4:   53107c21        lsr     w1, w1, #16
 9f8:   321a003c        orr     w28, w1, #0x40
 9fc:   17ffff74        b       7cc <project+0x1dc>
 a00:   53107c00        lsr     w0, w0, #16
 a04:   321a0000        orr     w0, w0, #0x40
 a08:   17ffff63        b       794 <project+0x1a4>
 a0c:   53107c00        lsr     w0, w0, #16
 a10:   321a0000        orr     w0, w0, #0x40
 a14:   78396b00        strh    w0, [x24, x25]
 a18:   91000b39        add     x25, x25, #0x2
 a1c:   eb17033f        cmp     x25, x23
 a20:   54fffa41        b.ne    968 <project+0x378>  // b.any
 a24:   17ffff83        b       830 <project+0x240>
 a28:   53107c00        lsr     w0, w0, #16
 a2c:   321a0000        orr     w0, w0, #0x40
 a30:   8b030042        add     x2, x2, x3
 a34:   780024a0        strh    w0, [x5], #2
 a38:   eb02003f        cmp     x1, x2
 a3c:   54fff221        b.ne    880 <project+0x290>  // b.any
 a40:   17ffffc3        b       94c <project+0x35c>

Disassembly of section .fini:

0000000000000a44 <_fini>:
 a44:   d503201f        nop
 a48:   a9bf7bfd        stp     x29, x30, [sp, #-16]!
 a4c:   910003fd        mov     x29, sp
 a50:   a8c17bfd        ldp     x29, x30, [sp], #16
 a54:   d65f03c0        ret
