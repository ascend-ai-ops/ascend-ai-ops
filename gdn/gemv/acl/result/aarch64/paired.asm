
/tmp/tmpfuhf13ge/paired.so:     file format elf64-littleaarch64


Disassembly of section .init:

Disassembly of section .plt:

Disassembly of section .text:

0000000000000a70 <project_acl>:
 a70:	f100003f 	cmp	x1, #0x0
 a74:	fa401864 	ccmp	x3, #0x0, #0x4, ne	// ne = any
 a78:	fa401804 	ccmp	x0, #0x0, #0x4, ne	// ne = any
 a7c:	540015c0 	b.eq	d34 <project_acl+0x2c4>  // b.none
 a80:	a9b97bfd 	stp	x29, x30, [sp, #-112]!
 a84:	910003fd 	mov	x29, sp
 a88:	a9025bf5 	stp	x21, x22, [sp, #32]
 a8c:	d2a05a15 	mov	x21, #0x2d00000             	// #47185920
 a90:	a90363f7 	stp	x23, x24, [sp, #48]
 a94:	aa0003f8 	mov	x24, x0
 a98:	910042a0 	add	x0, x21, #0x10
 a9c:	6d0627e8 	stp	d8, d9, [sp, #96]
 aa0:	1e2e1008 	fmov	s8, #1.000000000000000000e+00
 aa4:	91004037 	add	x23, x1, #0x10
 aa8:	8b150035 	add	x21, x1, x21
 aac:	8b000036 	add	x22, x1, x0
 ab0:	a90153f3 	stp	x19, x20, [sp, #16]
 ab4:	aa0303f3 	mov	x19, x3
 ab8:	a9046bf9 	stp	x25, x26, [sp, #64]
 abc:	91004319 	add	x25, x24, #0x10
 ac0:	528ffffa 	mov	w26, #0x7fff                	// #32767
 ac4:	a90573fb 	stp	x27, x28, [sp, #80]
 ac8:	aa0203fc 	mov	x28, x2
 acc:	d280001b 	mov	x27, #0x0                   	// #0
 ad0:	929fffe0 	mov	x0, #0xffffffffffff0000    	// #-65536
 ad4:	d280a001 	mov	x1, #0x500                 	// #1280
 ad8:	52800004 	mov	w4, #0x0                   	// #0
 adc:	f2bfa600 	movk	x0, #0xfd30, lsl #16
 ae0:	52800005 	mov	w5, #0x0                   	// #0
 ae4:	52800006 	mov	w6, #0x0                   	// #0
 ae8:	8b0002a2 	add	x2, x21, x0
 aec:	52aff007 	mov	w7, #0x7f800000            	// #2139095040
 af0:	4f000412 	movi	v18.4s, #0x0
 af4:	d1140020 	sub	x0, x1, #0x500
 af8:	4eb21e53 	mov	v19.16b, v18.16b
 afc:	4eb21e55 	mov	v21.16b, v18.16b
 b00:	4eb21e50 	mov	v16.16b, v18.16b
 b04:	4eb21e56 	mov	v22.16b, v18.16b
 b08:	4eb21e54 	mov	v20.16b, v18.16b
 b0c:	4eb21e57 	mov	v23.16b, v18.16b
 b10:	4eb21e51 	mov	v17.16b, v18.16b
 b14:	d503201f 	nop
 b18:	3ce06b01 	ldr	q1, [x24, x0]
 b1c:	3ce06845 	ldr	q5, [x2, x0]
 b20:	3ce06aa4 	ldr	q4, [x21, x0]
 b24:	3ce06b20 	ldr	q0, [x25, x0]
 b28:	3ce06ae3 	ldr	q3, [x23, x0]
 b2c:	3ce06ac2 	ldr	q2, [x22, x0]
 b30:	91008000 	add	x0, x0, #0x20
 b34:	2f10a427 	uxtl	v7.4s, v1.4h
 b38:	2f10a4bb 	uxtl	v27.4s, v5.4h
 b3c:	2f10a49a 	uxtl	v26.4s, v4.4h
 b40:	6f10a421 	uxtl2	v1.4s, v1.8h
 b44:	6f10a4a5 	uxtl2	v5.4s, v5.8h
 b48:	6f10a484 	uxtl2	v4.4s, v4.8h
 b4c:	2f10a406 	uxtl	v6.4s, v0.4h
 b50:	4f305421 	shl	v1.4s, v1.4s, #16
 b54:	2f10a479 	uxtl	v25.4s, v3.4h
 b58:	2f10a458 	uxtl	v24.4s, v2.4h
 b5c:	4f3054a5 	shl	v5.4s, v5.4s, #16
 b60:	6f10a400 	uxtl2	v0.4s, v0.8h
 b64:	6f10a463 	uxtl2	v3.4s, v3.8h
 b68:	6f10a442 	uxtl2	v2.4s, v2.8h
 b6c:	4f305484 	shl	v4.4s, v4.4s, #16
 b70:	4e25cc37 	fmla	v23.4s, v1.4s, v5.4s
 b74:	4f3054e7 	shl	v7.4s, v7.4s, #16
 b78:	4f3054c6 	shl	v6.4s, v6.4s, #16
 b7c:	4f305400 	shl	v0.4s, v0.4s, #16
 b80:	4f30577b 	shl	v27.4s, v27.4s, #16
 b84:	4e24cc35 	fmla	v21.4s, v1.4s, v4.4s
 b88:	4f30575a 	shl	v26.4s, v26.4s, #16
 b8c:	4f305725 	shl	v5.4s, v25.4s, #16
 b90:	4f305463 	shl	v3.4s, v3.4s, #16
 b94:	4f305701 	shl	v1.4s, v24.4s, #16
 b98:	4e3bccf1 	fmla	v17.4s, v7.4s, v27.4s
 b9c:	4f305442 	shl	v2.4s, v2.4s, #16
 ba0:	4e3accf0 	fmla	v16.4s, v7.4s, v26.4s
 ba4:	4e25ccd4 	fmla	v20.4s, v6.4s, v5.4s
 ba8:	4e23cc16 	fmla	v22.4s, v0.4s, v3.4s
 bac:	4e21ccd3 	fmla	v19.4s, v6.4s, v1.4s
 bb0:	4e22cc12 	fmla	v18.4s, v0.4s, v2.4s
 bb4:	eb01001f 	cmp	x0, x1
 bb8:	54fffb01 	b.ne	b18 <project_acl+0xa8>  // b.any
 bbc:	4e37d620 	fadd	v0.4s, v17.4s, v23.4s
 bc0:	4e36d694 	fadd	v20.4s, v20.4s, v22.4s
 bc4:	1e2700a1 	fmov	s1, w5
 bc8:	0f305422 	shl	v2.2s, v1.2s, #16
 bcc:	4e34d400 	fadd	v0.4s, v0.4s, v20.4s
 bd0:	6e20d400 	faddp	v0.4s, v0.4s, v0.4s
 bd4:	5e0c0401 	mov	s1, v0.s[1]
 bd8:	1e202820 	fadd	s0, s1, s0
 bdc:	1e222800 	fadd	s0, s0, s2
 be0:	1e260000 	fmov	w0, s0
 be4:	12007803 	and	w3, w0, #0x7fffffff
 be8:	6b07007f 	cmp	w3, w7
 bec:	54000928 	b.hi	d10 <project_acl+0x2a0>  // b.pmore
 bf0:	0b1a0003 	add	w3, w0, w26
 bf4:	d3504000 	ubfx	x0, x0, #16, #1
 bf8:	0b030000 	add	w0, w0, w3
 bfc:	53107c03 	lsr	w3, w0, #16
 c00:	2a0303e5 	mov	w5, w3
 c04:	4e35d600 	fadd	v0.4s, v16.4s, v21.4s
 c08:	4e32d673 	fadd	v19.4s, v19.4s, v18.4s
 c0c:	1e270081 	fmov	s1, w4
 c10:	0f305422 	shl	v2.2s, v1.2s, #16
 c14:	4e33d400 	fadd	v0.4s, v0.4s, v19.4s
 c18:	6e20d400 	faddp	v0.4s, v0.4s, v0.4s
 c1c:	5e0c0401 	mov	s1, v0.s[1]
 c20:	1e202820 	fadd	s0, s1, s0
 c24:	1e222800 	fadd	s0, s0, s2
 c28:	1e260000 	fmov	w0, s0
 c2c:	12007804 	and	w4, w0, #0x7fffffff
 c30:	6b07009f 	cmp	w4, w7
 c34:	54000668 	b.hi	d00 <project_acl+0x290>  // b.pmore
 c38:	0b1a0004 	add	w4, w0, w26
 c3c:	d3504000 	ubfx	x0, x0, #16, #1
 c40:	0b040000 	add	w0, w0, w4
 c44:	53107c14 	lsr	w20, w0, #16
 c48:	2a1403e4 	mov	w4, w20
 c4c:	110a00c6 	add	w6, w6, #0x280
 c50:	91140021 	add	x1, x1, #0x500
 c54:	712800df 	cmp	w6, #0xa00
 c58:	54fff4c1 	b.ne	af0 <project_acl+0x80>  // b.any
 c5c:	b40000bc 	cbz	x28, c70 <project_acl+0x200>
 c60:	d2890000 	mov	x0, #0x4800                	// #18432
 c64:	783b7b85 	strh	w5, [x28, x27, lsl #1]
 c68:	8b000380 	add	x0, x28, x0
 c6c:	783b7804 	strh	w4, [x0, x27, lsl #1]
 c70:	1e270060 	fmov	s0, w3
 c74:	0f305409 	shl	v9.2s, v0.2s, #16
 c78:	1e214120 	fneg	s0, s9
 c7c:	97fffe25 	bl	510 <expf@plt>
 c80:	1e282800 	fadd	s0, s0, s8
 c84:	1e270281 	fmov	s1, w20
 c88:	52aff001 	mov	w1, #0x7f800000            	// #2139095040
 c8c:	0f305421 	shl	v1.2s, v1.2s, #16
 c90:	1e201929 	fdiv	s9, s9, s0
 c94:	1e210920 	fmul	s0, s9, s1
 c98:	1e260000 	fmov	w0, s0
 c9c:	12007802 	and	w2, w0, #0x7fffffff
 ca0:	6b01005f 	cmp	w2, w1
 ca4:	540003e8 	b.hi	d20 <project_acl+0x2b0>  // b.pmore
 ca8:	0b1a0003 	add	w3, w0, w26
 cac:	d2828001 	mov	x1, #0x1400                	// #5120
 cb0:	d2848002 	mov	x2, #0x2400                	// #9216
 cb4:	d3504000 	ubfx	x0, x0, #16, #1
 cb8:	0b030000 	add	w0, w0, w3
 cbc:	53107c00 	lsr	w0, w0, #16
 cc0:	783b7a60 	strh	w0, [x19, x27, lsl #1]
 cc4:	9100077b 	add	x27, x27, #0x1
 cc8:	8b0102b5 	add	x21, x21, x1
 ccc:	8b0102f7 	add	x23, x23, x1
 cd0:	8b0102d6 	add	x22, x22, x1
 cd4:	eb02037f 	cmp	x27, x2
 cd8:	54ffefc1 	b.ne	ad0 <project_acl+0x60>  // b.any
 cdc:	a94153f3 	ldp	x19, x20, [sp, #16]
 ce0:	a9425bf5 	ldp	x21, x22, [sp, #32]
 ce4:	a94363f7 	ldp	x23, x24, [sp, #48]
 ce8:	a9446bf9 	ldp	x25, x26, [sp, #64]
 cec:	a94573fb 	ldp	x27, x28, [sp, #80]
 cf0:	6d4627e8 	ldp	d8, d9, [sp, #96]
 cf4:	52800000 	mov	w0, #0x0                   	// #0
 cf8:	a8c77bfd 	ldp	x29, x30, [sp], #112
 cfc:	d65f03c0 	ret
 d00:	53107c00 	lsr	w0, w0, #16
 d04:	321a0004 	orr	w4, w0, #0x40
 d08:	2a0403f4 	mov	w20, w4
 d0c:	17ffffd0 	b	c4c <project_acl+0x1dc>
 d10:	53107c00 	lsr	w0, w0, #16
 d14:	321a0005 	orr	w5, w0, #0x40
 d18:	2a0503e3 	mov	w3, w5
 d1c:	17ffffba 	b	c04 <project_acl+0x194>
 d20:	53107c00 	lsr	w0, w0, #16
 d24:	d2828001 	mov	x1, #0x1400                	// #5120
 d28:	321a0000 	orr	w0, w0, #0x40
 d2c:	d2848002 	mov	x2, #0x2400                	// #9216
 d30:	17ffffe4 	b	cc0 <project_acl+0x250>
 d34:	52800020 	mov	w0, #0x1                   	// #1
 d38:	d65f03c0 	ret

Disassembly of section .fini:
