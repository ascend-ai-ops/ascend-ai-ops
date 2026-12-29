
/tmp/tmpncexcozp/paired.so:     file format elf64-x86-64


Disassembly of section .init:

Disassembly of section .plt:

Disassembly of section .plt.got:

Disassembly of section .plt.sec:

Disassembly of section .text:

0000000000001580 <project_acl>:
    1580:	f3 0f 1e fa          	endbr64
    1584:	41 57                	push   %r15
    1586:	41 56                	push   %r14
    1588:	49 89 d6             	mov    %rdx,%r14
    158b:	41 55                	push   %r13
    158d:	41 54                	push   %r12
    158f:	55                   	push   %rbp
    1590:	53                   	push   %rbx
    1591:	48 89 cb             	mov    %rcx,%rbx
    1594:	48 83 ec 18          	sub    $0x18,%rsp
    1598:	48 85 f6             	test   %rsi,%rsi
    159b:	0f 94 c2             	sete   %dl
    159e:	48 85 c9             	test   %rcx,%rcx
    15a1:	0f 94 c1             	sete   %cl
    15a4:	08 ca                	or     %cl,%dl
    15a6:	0f 85 5f 02 00 00    	jne    180b <project_acl+0x28b>
    15ac:	48 85 ff             	test   %rdi,%rdi
    15af:	0f 84 56 02 00 00    	je     180b <project_acl+0x28b>
    15b5:	49 89 f7             	mov    %rsi,%r15
    15b8:	45 31 ed             	xor    %r13d,%r13d
    15bb:	48 8d af 00 05 00 00 	lea    0x500(%rdi),%rbp
    15c2:	48 89 e9             	mov    %rbp,%rcx
    15c5:	4d 89 f8             	mov    %r15,%r8
    15c8:	31 f6                	xor    %esi,%esi
    15ca:	45 31 c9             	xor    %r9d,%r9d
    15cd:	31 ff                	xor    %edi,%edi
    15cf:	c5 f9 ef c0          	vpxor  %xmm0,%xmm0,%xmm0
    15d3:	c5 c0 57 ff          	vxorps %xmm7,%xmm7,%xmm7
    15d7:	48 8d 91 00 fb ff ff 	lea    -0x500(%rcx),%rdx
    15de:	4c 89 c0             	mov    %r8,%rax
    15e1:	c5 f8 28 d7          	vmovaps %xmm7,%xmm2
    15e5:	c5 f8 28 f7          	vmovaps %xmm7,%xmm6
    15e9:	c5 f8 28 ef          	vmovaps %xmm7,%xmm5
    15ed:	c5 78 28 df          	vmovaps %xmm7,%xmm11
    15f1:	c5 f8 28 df          	vmovaps %xmm7,%xmm3
    15f5:	c5 78 28 d7          	vmovaps %xmm7,%xmm10
    15f9:	c5 78 28 cf          	vmovaps %xmm7,%xmm9
    15fd:	0f 1f 00             	nopl   (%rax)
    1600:	c5 79 61 02          	vpunpcklwd (%rdx),%xmm0,%xmm8
    1604:	c5 f9 69 0a          	vpunpckhwd (%rdx),%xmm0,%xmm1
    1608:	48 83 c2 20          	add    $0x20,%rdx
    160c:	48 83 c0 20          	add    $0x20,%rax
    1610:	c5 79 61 60 e0       	vpunpcklwd -0x20(%rax),%xmm0,%xmm12
    1615:	c5 f9 69 60 e0       	vpunpckhwd -0x20(%rax),%xmm0,%xmm4
    161a:	c4 42 19 b8 c8       	vfmadd231ps %xmm8,%xmm12,%xmm9
    161f:	c4 62 59 b8 d1       	vfmadd231ps %xmm1,%xmm4,%xmm10
    1624:	c5 79 61 a0 e0 ff cf 	vpunpcklwd 0x2cfffe0(%rax),%xmm0,%xmm12
    162b:	02
    162c:	c5 f9 69 a0 e0 ff cf 	vpunpckhwd 0x2cfffe0(%rax),%xmm0,%xmm4
    1633:	02
    1634:	c4 c2 19 b8 e8       	vfmadd231ps %xmm8,%xmm12,%xmm5
    1639:	c5 79 61 42 f0       	vpunpcklwd -0x10(%rdx),%xmm0,%xmm8
    163e:	c5 79 61 60 f0       	vpunpcklwd -0x10(%rax),%xmm0,%xmm12
    1643:	c4 e2 59 b8 f1       	vfmadd231ps %xmm1,%xmm4,%xmm6
    1648:	c5 f9 69 4a f0       	vpunpckhwd -0x10(%rdx),%xmm0,%xmm1
    164d:	c5 f9 69 60 f0       	vpunpckhwd -0x10(%rax),%xmm0,%xmm4
    1652:	c4 c2 19 b8 d8       	vfmadd231ps %xmm8,%xmm12,%xmm3
    1657:	c5 79 61 a0 f0 ff cf 	vpunpcklwd 0x2cffff0(%rax),%xmm0,%xmm12
    165e:	02
    165f:	c4 62 59 b8 d9       	vfmadd231ps %xmm1,%xmm4,%xmm11
    1664:	c5 f9 69 a0 f0 ff cf 	vpunpckhwd 0x2cffff0(%rax),%xmm0,%xmm4
    166b:	02
    166c:	c4 c2 19 b8 d0       	vfmadd231ps %xmm8,%xmm12,%xmm2
    1671:	c4 e2 59 b8 f9       	vfmadd231ps %xmm1,%xmm4,%xmm7
    1676:	48 39 ca             	cmp    %rcx,%rdx
    1679:	75 85                	jne    1600 <project_acl+0x80>
    167b:	c4 c1 60 58 cb       	vaddps %xmm11,%xmm3,%xmm1
    1680:	c4 41 30 58 ca       	vaddps %xmm10,%xmm9,%xmm9
    1685:	41 c1 e1 10          	shl    $0x10,%r9d
    1689:	c4 c1 79 6e d9       	vmovd  %r9d,%xmm3
    168e:	c4 c1 70 58 c9       	vaddps %xmm9,%xmm1,%xmm1
    1693:	c5 f3 7c c9          	vhaddps %xmm1,%xmm1,%xmm1
    1697:	c5 f3 7c c9          	vhaddps %xmm1,%xmm1,%xmm1
    169b:	c5 f2 58 db          	vaddss %xmm3,%xmm1,%xmm3
    169f:	c5 f9 7e d8          	vmovd  %xmm3,%eax
    16a3:	89 c2                	mov    %eax,%edx
    16a5:	81 e2 ff ff ff 7f    	and    $0x7fffffff,%edx
    16ab:	81 fa 00 00 80 7f    	cmp    $0x7f800000,%edx
    16b1:	0f 87 39 01 00 00    	ja     17f0 <project_acl+0x270>
    16b7:	89 c2                	mov    %eax,%edx
    16b9:	c1 ea 10             	shr    $0x10,%edx
    16bc:	83 e2 01             	and    $0x1,%edx
    16bf:	44 8d a4 10 ff 7f 00 	lea    0x7fff(%rax,%rdx,1),%r12d
    16c6:	00
    16c7:	41 c1 ec 10          	shr    $0x10,%r12d
    16cb:	45 89 e1             	mov    %r12d,%r9d
    16ce:	c5 e8 58 cf          	vaddps %xmm7,%xmm2,%xmm1
    16d2:	c5 d0 58 ee          	vaddps %xmm6,%xmm5,%xmm5
    16d6:	c1 e6 10             	shl    $0x10,%esi
    16d9:	c5 f9 6e f6          	vmovd  %esi,%xmm6
    16dd:	c5 f0 58 cd          	vaddps %xmm5,%xmm1,%xmm1
    16e1:	c5 f3 7c c9          	vhaddps %xmm1,%xmm1,%xmm1
    16e5:	c5 f3 7c c9          	vhaddps %xmm1,%xmm1,%xmm1
    16e9:	c5 f2 58 d6          	vaddss %xmm6,%xmm1,%xmm2
    16ed:	c5 f9 7e d0          	vmovd  %xmm2,%eax
    16f1:	89 c2                	mov    %eax,%edx
    16f3:	81 e2 ff ff ff 7f    	and    $0x7fffffff,%edx
    16f9:	81 fa 00 00 80 7f    	cmp    $0x7f800000,%edx
    16ff:	0f 87 db 00 00 00    	ja     17e0 <project_acl+0x260>
    1705:	89 c2                	mov    %eax,%edx
    1707:	c1 ea 10             	shr    $0x10,%edx
    170a:	83 e2 01             	and    $0x1,%edx
    170d:	8d 84 10 ff 7f 00 00 	lea    0x7fff(%rax,%rdx,1),%eax
    1714:	c1 e8 10             	shr    $0x10,%eax
    1717:	89 c6                	mov    %eax,%esi
    1719:	81 c7 80 02 00 00    	add    $0x280,%edi
    171f:	49 81 c0 00 05 00 00 	add    $0x500,%r8
    1726:	48 81 c1 00 05 00 00 	add    $0x500,%rcx
    172d:	81 ff 00 0a 00 00    	cmp    $0xa00,%edi
    1733:	0f 85 9a fe ff ff    	jne    15d3 <project_acl+0x53>
    1739:	4d 85 f6             	test   %r14,%r14
    173c:	74 0e                	je     174c <project_acl+0x1cc>
    173e:	66 47 89 0c 2e       	mov    %r9w,(%r14,%r13,1)
    1743:	66 43 89 b4 2e 00 48 	mov    %si,0x4800(%r14,%r13,1)
    174a:	00 00
    174c:	41 c1 e4 10          	shl    $0x10,%r12d
    1750:	89 44 24 0c          	mov    %eax,0xc(%rsp)
    1754:	c4 c1 79 6e fc       	vmovd  %r12d,%xmm7
    1759:	c5 c0 57 05 9f 08 00 	vxorps 0x89f(%rip),%xmm7,%xmm0        # 2000 <_fini+0x7e0>
    1760:	00
    1761:	e8 ea f8 ff ff       	call   1050 <expf@plt>
    1766:	c4 c1 79 6e fc       	vmovd  %r12d,%xmm7
    176b:	8b 44 24 0c          	mov    0xc(%rsp),%eax
    176f:	c5 fa 58 05 99 08 00 	vaddss 0x899(%rip),%xmm0,%xmm0        # 2010 <_fini+0x7f0>
    1776:	00
    1777:	c1 e0 10             	shl    $0x10,%eax
    177a:	c5 c2 5e c0          	vdivss %xmm0,%xmm7,%xmm0
    177e:	c5 f9 6e f8          	vmovd  %eax,%xmm7
    1782:	c5 fa 59 ff          	vmulss %xmm7,%xmm0,%xmm7
    1786:	c5 f9 7e f8          	vmovd  %xmm7,%eax
    178a:	89 c2                	mov    %eax,%edx
    178c:	81 e2 ff ff ff 7f    	and    $0x7fffffff,%edx
    1792:	81 fa 00 00 80 7f    	cmp    $0x7f800000,%edx
    1798:	77 69                	ja     1803 <project_acl+0x283>
    179a:	89 c2                	mov    %eax,%edx
    179c:	c1 ea 10             	shr    $0x10,%edx
    179f:	83 e2 01             	and    $0x1,%edx
    17a2:	8d 84 10 ff 7f 00 00 	lea    0x7fff(%rax,%rdx,1),%eax
    17a9:	c1 e8 10             	shr    $0x10,%eax
    17ac:	66 42 89 04 2b       	mov    %ax,(%rbx,%r13,1)
    17b1:	49 83 c5 02          	add    $0x2,%r13
    17b5:	49 81 c7 00 14 00 00 	add    $0x1400,%r15
    17bc:	49 81 fd 00 48 00 00 	cmp    $0x4800,%r13
    17c3:	0f 85 f9 fd ff ff    	jne    15c2 <project_acl+0x42>
    17c9:	48 83 c4 18          	add    $0x18,%rsp
    17cd:	31 c0                	xor    %eax,%eax
    17cf:	5b                   	pop    %rbx
    17d0:	5d                   	pop    %rbp
    17d1:	41 5c                	pop    %r12
    17d3:	41 5d                	pop    %r13
    17d5:	41 5e                	pop    %r14
    17d7:	41 5f                	pop    %r15
    17d9:	c3                   	ret
    17da:	66 0f 1f 44 00 00    	nopw   0x0(%rax,%rax,1)
    17e0:	c1 e8 10             	shr    $0x10,%eax
    17e3:	89 c6                	mov    %eax,%esi
    17e5:	83 ce 40             	or     $0x40,%esi
    17e8:	0f b7 c6             	movzwl %si,%eax
    17eb:	e9 29 ff ff ff       	jmp    1719 <project_acl+0x199>
    17f0:	c1 e8 10             	shr    $0x10,%eax
    17f3:	41 89 c1             	mov    %eax,%r9d
    17f6:	41 83 c9 40          	or     $0x40,%r9d
    17fa:	45 0f b7 e1          	movzwl %r9w,%r12d
    17fe:	e9 cb fe ff ff       	jmp    16ce <project_acl+0x14e>
    1803:	c1 e8 10             	shr    $0x10,%eax
    1806:	83 c8 40             	or     $0x40,%eax
    1809:	eb a1                	jmp    17ac <project_acl+0x22c>
    180b:	48 83 c4 18          	add    $0x18,%rsp
    180f:	b8 01 00 00 00       	mov    $0x1,%eax
    1814:	5b                   	pop    %rbx
    1815:	5d                   	pop    %rbp
    1816:	41 5c                	pop    %r12
    1818:	41 5d                	pop    %r13
    181a:	41 5e                	pop    %r14
    181c:	41 5f                	pop    %r15
    181e:	c3                   	ret

Disassembly of section .fini:
