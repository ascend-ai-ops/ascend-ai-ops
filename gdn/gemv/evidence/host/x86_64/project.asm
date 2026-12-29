native.so:     file format elf64-x86-64


Disassembly of section .init:

0000000000001000 <_init>:
    1000:       f3 0f 1e fa             endbr64
    1004:       48 83 ec 08             sub    $0x8,%rsp
    1008:       48 8b 05 b9 2f 00 00    mov    0x2fb9(%rip),%rax        # 3fc8 <__gmon_start__@Base>
    100f:       48 85 c0                test   %rax,%rax
    1012:       74 02                   je     1016 <_init+0x16>
    1014:       ff d0                   call   *%rax
    1016:       48 83 c4 08             add    $0x8,%rsp
    101a:       c3                      ret

Disassembly of section .plt:

0000000000001020 <.plt>:
    1020:       ff 35 ca 2f 00 00       push   0x2fca(%rip)        # 3ff0 <_GLOBAL_OFFSET_TABLE_+0x8>
    1026:       ff 25 cc 2f 00 00       jmp    *0x2fcc(%rip)        # 3ff8 <_GLOBAL_OFFSET_TABLE_+0x10>
    102c:       0f 1f 40 00             nopl   0x0(%rax)
    1030:       f3 0f 1e fa             endbr64
    1034:       68 00 00 00 00          push   $0x0
    1039:       e9 e2 ff ff ff          jmp    1020 <_init+0x20>
    103e:       66 90                   xchg   %ax,%ax

Disassembly of section .plt.got:

0000000000001040 <__cxa_finalize@plt>:
    1040:       f3 0f 1e fa             endbr64
    1044:       ff 25 8e 2f 00 00       jmp    *0x2f8e(%rip)        # 3fd8 <__cxa_finalize@Base>
    104a:       66 0f 1f 44 00 00       nopw   0x0(%rax,%rax,1)

Disassembly of section .plt.sec:

0000000000001050 <expf@plt>:
    1050:       f3 0f 1e fa             endbr64
    1054:       ff 25 a6 2f 00 00       jmp    *0x2fa6(%rip)        # 4000 <expf@GLIBC_2.27>
    105a:       66 0f 1f 44 00 00       nopw   0x0(%rax,%rax,1)

Disassembly of section .text:

0000000000001060 <deregister_tm_clones>:
    1060:       48 8d 3d a9 2f 00 00    lea    0x2fa9(%rip),%rdi        # 4010 <completed.0>
    1067:       48 8d 05 a2 2f 00 00    lea    0x2fa2(%rip),%rax        # 4010 <completed.0>
    106e:       48 39 f8                cmp    %rdi,%rax
    1071:       74 15                   je     1088 <deregister_tm_clones+0x28>
    1073:       48 8b 05 56 2f 00 00    mov    0x2f56(%rip),%rax        # 3fd0 <_ITM_deregisterTMCloneTable@Base>
    107a:       48 85 c0                test   %rax,%rax
    107d:       74 09                   je     1088 <deregister_tm_clones+0x28>
    107f:       ff e0                   jmp    *%rax
    1081:       0f 1f 80 00 00 00 00    nopl   0x0(%rax)
    1088:       c3                      ret
    1089:       0f 1f 80 00 00 00 00    nopl   0x0(%rax)

0000000000001090 <register_tm_clones>:
    1090:       48 8d 3d 79 2f 00 00    lea    0x2f79(%rip),%rdi        # 4010 <completed.0>
    1097:       48 8d 35 72 2f 00 00    lea    0x2f72(%rip),%rsi        # 4010 <completed.0>
    109e:       48 29 fe                sub    %rdi,%rsi
    10a1:       48 89 f0                mov    %rsi,%rax
    10a4:       48 c1 ee 3f             shr    $0x3f,%rsi
    10a8:       48 c1 f8 03             sar    $0x3,%rax
    10ac:       48 01 c6                add    %rax,%rsi
    10af:       48 d1 fe                sar    $1,%rsi
    10b2:       74 14                   je     10c8 <register_tm_clones+0x38>
    10b4:       48 8b 05 25 2f 00 00    mov    0x2f25(%rip),%rax        # 3fe0 <_ITM_registerTMCloneTable@Base>
    10bb:       48 85 c0                test   %rax,%rax
    10be:       74 08                   je     10c8 <register_tm_clones+0x38>
    10c0:       ff e0                   jmp    *%rax
    10c2:       66 0f 1f 44 00 00       nopw   0x0(%rax,%rax,1)
    10c8:       c3                      ret
    10c9:       0f 1f 80 00 00 00 00    nopl   0x0(%rax)

00000000000010d0 <__do_global_dtors_aux>:
    10d0:       f3 0f 1e fa             endbr64
    10d4:       80 3d 35 2f 00 00 00    cmpb   $0x0,0x2f35(%rip)        # 4010 <completed.0>
    10db:       75 2b                   jne    1108 <__do_global_dtors_aux+0x38>
    10dd:       55                      push   %rbp
    10de:       48 83 3d f2 2e 00 00    cmpq   $0x0,0x2ef2(%rip)        # 3fd8 <__cxa_finalize@Base>
    10e5:       00
    10e6:       48 89 e5                mov    %rsp,%rbp
    10e9:       74 0c                   je     10f7 <__do_global_dtors_aux+0x27>
    10eb:       48 8b 3d 16 2f 00 00    mov    0x2f16(%rip),%rdi        # 4008 <__dso_handle>
    10f2:       e8 49 ff ff ff          call   1040 <__cxa_finalize@plt>
    10f7:       e8 64 ff ff ff          call   1060 <deregister_tm_clones>
    10fc:       c6 05 0d 2f 00 00 01    movb   $0x1,0x2f0d(%rip)        # 4010 <completed.0>
    1103:       5d                      pop    %rbp
    1104:       c3                      ret
    1105:       0f 1f 00                nopl   (%rax)
    1108:       c3                      ret
    1109:       0f 1f 80 00 00 00 00    nopl   0x0(%rax)

0000000000001110 <frame_dummy>:
    1110:       f3 0f 1e fa             endbr64
    1114:       e9 77 ff ff ff          jmp    1090 <register_tm_clones>
    1119:       0f 1f 80 00 00 00 00    nopl   0x0(%rax)

0000000000001120 <project>:
    1120:       f3 0f 1e fa             endbr64
    1124:       48 85 ff                test   %rdi,%rdi
    1127:       0f 84 48 04 00 00       je     1575 <project+0x455>
    112d:       41 57                   push   %r15
    112f:       41 56                   push   %r14
    1131:       49 89 f6                mov    %rsi,%r14
    1134:       41 55                   push   %r13
    1136:       41 54                   push   %r12
    1138:       55                      push   %rbp
    1139:       53                      push   %rbx
    113a:       48 83 ec 28             sub    $0x28,%rsp
    113e:       48 85 f6                test   %rsi,%rsi
    1141:       0f 84 23 02 00 00       je     136a <project+0x24a>
    1147:       48 89 cb                mov    %rcx,%rbx
    114a:       48 85 c9                test   %rcx,%rcx
    114d:       0f 84 17 02 00 00       je     136a <project+0x24a>
    1153:       44 89 c0                mov    %r8d,%eax
    1156:       41 83 f8 01             cmp    $0x1,%r8d
    115a:       0f 87 0a 02 00 00       ja     136a <project+0x24a>
    1160:       49 89 fc                mov    %rdi,%r12
    1163:       49 89 d5                mov    %rdx,%r13
    1166:       41 f6 c0 01             test   $0x1,%r8b
    116a:       75 0e                   jne    117a <project+0x5a>
    116c:       ba 01 00 00 00          mov    $0x1,%edx
    1171:       4d 85 ed                test   %r13,%r13
    1174:       0f 84 f5 01 00 00       je     136f <project+0x24f>
    117a:       85 c0                   test   %eax,%eax
    117c:       0f 84 fe 01 00 00       je     1380 <project+0x260>
    1182:       c5 fa 10 35 76 0e 00    vmovss 0xe76(%rip),%xmm6        # 2000 <_fini+0xa84>
    1189:       00
    118a:       48 89 dd                mov    %rbx,%rbp
    118d:       c5 f1 ef c9             vpxor  %xmm1,%xmm1,%xmm1
    1191:       49 8d 86 00 00 d0 02    lea    0x2d00000(%r14),%rax
    1198:       c5 f8 29 34 24          vmovaps %xmm6,(%rsp)
    119d:       c5 fa 10 35 6b 0e 00    vmovss 0xe6b(%rip),%xmm6        # 2010 <_fini+0xa94>
    11a4:       00
    11a5:       4d 8d bc 24 00 14 00    lea    0x1400(%r12),%r15
    11ac:       00
    11ad:       48 89 44 24 18          mov    %rax,0x18(%rsp)
    11b2:       c5 fa 11 74 24 14       vmovss %xmm6,0x14(%rsp)
    11b8:       0f 1f 84 00 00 00 00    nopl   0x0(%rax,%rax,1)
    11bf:       00
    11c0:       c4 41 30 57 c9          vxorps %xmm9,%xmm9,%xmm9
    11c5:       4c 89 e2                mov    %r12,%rdx
    11c8:       4c 89 f0                mov    %r14,%rax
    11cb:       c5 78 29 cd             vmovaps %xmm9,%xmm5
    11cf:       c4 41 78 28 d9          vmovaps %xmm9,%xmm11
    11d4:       c5 78 29 cc             vmovaps %xmm9,%xmm4
    11d8:       c4 41 78 28 c1          vmovaps %xmm9,%xmm8
    11dd:       c5 78 29 ce             vmovaps %xmm9,%xmm6
    11e1:       c4 41 78 28 d1          vmovaps %xmm9,%xmm10
    11e6:       c5 78 29 cf             vmovaps %xmm9,%xmm7
    11ea:       66 0f 1f 44 00 00       nopw   0x0(%rax,%rax,1)
    11f0:       c5 f1 61 1a             vpunpcklwd (%rdx),%xmm1,%xmm3
    11f4:       c5 f1 69 02             vpunpckhwd (%rdx),%xmm1,%xmm0
    11f8:       48 83 c2 20             add    $0x20,%rdx
    11fc:       48 83 c0 20             add    $0x20,%rax
    1200:       c5 71 61 60 e0          vpunpcklwd -0x20(%rax),%xmm1,%xmm12
    1205:       c5 f1 69 50 e0          vpunpckhwd -0x20(%rax),%xmm1,%xmm2
    120a:       c4 e2 19 b8 fb          vfmadd231ps %xmm3,%xmm12,%xmm7
    120f:       c4 62 69 b8 d0          vfmadd231ps %xmm0,%xmm2,%xmm10
    1214:       c5 71 61 a0 e0 ff cf    vpunpcklwd 0x2cfffe0(%rax),%xmm1,%xmm12
    121b:       02
    121c:       c5 f1 69 90 e0 ff cf    vpunpckhwd 0x2cfffe0(%rax),%xmm1,%xmm2
    1223:       02
    1224:       c4 e2 19 b8 f3          vfmadd231ps %xmm3,%xmm12,%xmm6
    1229:       c5 f1 61 5a f0          vpunpcklwd -0x10(%rdx),%xmm1,%xmm3
    122e:       c5 71 61 60 f0          vpunpcklwd -0x10(%rax),%xmm1,%xmm12
    1233:       c4 62 69 b8 c0          vfmadd231ps %xmm0,%xmm2,%xmm8
    1238:       c5 f1 69 42 f0          vpunpckhwd -0x10(%rdx),%xmm1,%xmm0
    123d:       c5 f1 69 50 f0          vpunpckhwd -0x10(%rax),%xmm1,%xmm2
    1242:       c4 e2 19 b8 e3          vfmadd231ps %xmm3,%xmm12,%xmm4
    1247:       c5 71 61 a0 f0 ff cf    vpunpcklwd 0x2cffff0(%rax),%xmm1,%xmm12
    124e:       02
    124f:       c4 62 69 b8 d8          vfmadd231ps %xmm0,%xmm2,%xmm11
    1254:       c5 f1 69 90 f0 ff cf    vpunpckhwd 0x2cffff0(%rax),%xmm1,%xmm2
    125b:       02
    125c:       c4 e2 19 b8 eb          vfmadd231ps %xmm3,%xmm12,%xmm5
    1261:       c4 62 69 b8 c8          vfmadd231ps %xmm0,%xmm2,%xmm9
    1266:       4c 39 fa                cmp    %r15,%rdx
    1269:       75 85                   jne    11f0 <project+0xd0>
    126b:       c4 c1 58 58 c3          vaddps %xmm11,%xmm4,%xmm0
    1270:       c4 c1 40 58 fa          vaddps %xmm10,%xmm7,%xmm7
    1275:       c5 f8 58 c7             vaddps %xmm7,%xmm0,%xmm0
    1279:       c5 fb 7c c0             vhaddps %xmm0,%xmm0,%xmm0
    127d:       c5 fb 7c c0             vhaddps %xmm0,%xmm0,%xmm0
    1281:       c5 f9 7e c0             vmovd  %xmm0,%eax
    1285:       89 c2                   mov    %eax,%edx
    1287:       81 e2 ff ff ff 7f       and    $0x7fffffff,%edx
    128d:       81 fa 00 00 80 7f       cmp    $0x7f800000,%edx
    1293:       0f 87 cc 02 00 00       ja     1565 <project+0x445>
    1299:       89 c2                   mov    %eax,%edx
    129b:       c1 ea 10                shr    $0x10,%edx
    129e:       83 e2 01                and    $0x1,%edx
    12a1:       8d 9c 10 ff 7f 00 00    lea    0x7fff(%rax,%rdx,1),%ebx
    12a8:       c1 eb 10                shr    $0x10,%ebx
    12ab:       c4 c1 50 58 c1          vaddps %xmm9,%xmm5,%xmm0
    12b0:       c4 c1 48 58 f0          vaddps %xmm8,%xmm6,%xmm6
    12b5:       c5 f8 58 c6             vaddps %xmm6,%xmm0,%xmm0
    12b9:       c5 fb 7c c0             vhaddps %xmm0,%xmm0,%xmm0
    12bd:       c5 fb 7c c0             vhaddps %xmm0,%xmm0,%xmm0
    12c1:       c5 f9 7e c0             vmovd  %xmm0,%eax
    12c5:       89 c2                   mov    %eax,%edx
    12c7:       81 e2 ff ff ff 7f       and    $0x7fffffff,%edx
    12cd:       81 fa 00 00 80 7f       cmp    $0x7f800000,%edx
    12d3:       0f 87 79 02 00 00       ja     1552 <project+0x432>
    12d9:       89 c2                   mov    %eax,%edx
    12db:       c1 ea 10                shr    $0x10,%edx
    12de:       83 e2 01                and    $0x1,%edx
    12e1:       44 8d ac 10 ff 7f 00    lea    0x7fff(%rax,%rdx,1),%r13d
    12e8:       00
    12e9:       41 c1 ed 10             shr    $0x10,%r13d
    12ed:       c1 e3 10                shl    $0x10,%ebx
    12f0:       41 c1 e5 10             shl    $0x10,%r13d
    12f4:       c5 f9 6e eb             vmovd  %ebx,%xmm5
    12f8:       c5 d0 57 04 24          vxorps (%rsp),%xmm5,%xmm0
    12fd:       e8 4e fd ff ff          call   1050 <expf@plt>
    1302:       c5 fa 58 44 24 14       vaddss 0x14(%rsp),%xmm0,%xmm0
    1308:       c5 f9 6e eb             vmovd  %ebx,%xmm5
    130c:       c4 c1 79 6e e5          vmovd  %r13d,%xmm4
    1311:       c5 f1 ef c9             vpxor  %xmm1,%xmm1,%xmm1
    1315:       c5 d2 5e c0             vdivss %xmm0,%xmm5,%xmm0
    1319:       c5 fa 59 f4             vmulss %xmm4,%xmm0,%xmm6
    131d:       c4 c1 79 7e f5          vmovd  %xmm6,%r13d
    1322:       44 89 e8                mov    %r13d,%eax
    1325:       25 ff ff ff 7f          and    $0x7fffffff,%eax
    132a:       3d 00 00 80 7f          cmp    $0x7f800000,%eax
    132f:       0f 87 0b 02 00 00       ja     1540 <project+0x420>
    1335:       44 89 e8                mov    %r13d,%eax
    1338:       c1 e8 10                shr    $0x10,%eax
    133b:       83 e0 01                and    $0x1,%eax
    133e:       41 8d 84 05 ff 7f 00    lea    0x7fff(%r13,%rax,1),%eax
    1345:       00
    1346:       c1 e8 10                shr    $0x10,%eax
    1349:       66 89 45 00             mov    %ax,0x0(%rbp)
    134d:       48 8b 44 24 18          mov    0x18(%rsp),%rax
    1352:       49 81 c6 00 14 00 00    add    $0x1400,%r14
    1359:       48 83 c5 02             add    $0x2,%rbp
    135d:       49 39 c6                cmp    %rax,%r14
    1360:       0f 85 5a fe ff ff       jne    11c0 <project+0xa0>
    1366:       31 d2                   xor    %edx,%edx
    1368:       eb 05                   jmp    136f <project+0x24f>
    136a:       ba 01 00 00 00          mov    $0x1,%edx
    136f:       48 83 c4 28             add    $0x28,%rsp
    1373:       89 d0                   mov    %edx,%eax
    1375:       5b                      pop    %rbx
    1376:       5d                      pop    %rbp
    1377:       41 5c                   pop    %r12
    1379:       41 5d                   pop    %r13
    137b:       41 5e                   pop    %r14
    137d:       41 5f                   pop    %r15
    137f:       c3                      ret
    1380:       4c 89 e9                mov    %r13,%rcx
    1383:       4c 89 f2                mov    %r14,%rdx
    1386:       49 8d be 00 00 a0 05    lea    0x5a00000(%r14),%rdi
    138d:       c5 f9 ef c0             vpxor  %xmm0,%xmm0,%xmm0
    1391:       0f 1f 80 00 00 00 00    nopl   0x0(%rax)
    1398:       c5 c8 57 f6             vxorps %xmm6,%xmm6,%xmm6
    139c:       31 c0                   xor    %eax,%eax
    139e:       c5 f8 28 de             vmovaps %xmm6,%xmm3
    13a2:       c5 f8 28 ee             vmovaps %xmm6,%xmm5
    13a6:       c5 f8 28 e6             vmovaps %xmm6,%xmm4
    13aa:       66 0f 1f 44 00 00       nopw   0x0(%rax,%rax,1)
    13b0:       c4 c1 79 61 3c 04       vpunpcklwd (%r12,%rax,1),%xmm0,%xmm7
    13b6:       c4 c1 79 69 0c 04       vpunpckhwd (%r12,%rax,1),%xmm0,%xmm1
    13bc:       c5 79 61 04 02          vpunpcklwd (%rdx,%rax,1),%xmm0,%xmm8
    13c1:       c5 f9 69 14 02          vpunpckhwd (%rdx,%rax,1),%xmm0,%xmm2
    13c6:       c4 e2 39 b8 e7          vfmadd231ps %xmm7,%xmm8,%xmm4
    13cb:       c4 e2 69 b8 e9          vfmadd231ps %xmm1,%xmm2,%xmm5
    13d0:       c4 c1 79 61 7c 04 10    vpunpcklwd 0x10(%r12,%rax,1),%xmm0,%xmm7
    13d7:       c4 c1 79 69 4c 04 10    vpunpckhwd 0x10(%r12,%rax,1),%xmm0,%xmm1
    13de:       c5 79 61 44 02 10       vpunpcklwd 0x10(%rdx,%rax,1),%xmm0,%xmm8
    13e4:       c5 f9 69 54 02 10       vpunpckhwd 0x10(%rdx,%rax,1),%xmm0,%xmm2
    13ea:       48 83 c0 20             add    $0x20,%rax
    13ee:       c4 e2 39 b8 df          vfmadd231ps %xmm7,%xmm8,%xmm3
    13f3:       c4 e2 69 b8 f1          vfmadd231ps %xmm1,%xmm2,%xmm6
    13f8:       48 3d 00 14 00 00       cmp    $0x1400,%rax
    13fe:       75 b0                   jne    13b0 <project+0x290>
    1400:       c5 e0 58 ce             vaddps %xmm6,%xmm3,%xmm1
    1404:       c5 d8 58 e5             vaddps %xmm5,%xmm4,%xmm4
    1408:       c5 f0 58 cc             vaddps %xmm4,%xmm1,%xmm1
    140c:       c5 f3 7c c9             vhaddps %xmm1,%xmm1,%xmm1
    1410:       c5 f3 7c c9             vhaddps %xmm1,%xmm1,%xmm1
    1414:       c5 f9 7e c8             vmovd  %xmm1,%eax
    1418:       89 c6                   mov    %eax,%esi
    141a:       81 e6 ff ff ff 7f       and    $0x7fffffff,%esi
    1420:       81 fe 00 00 80 7f       cmp    $0x7f800000,%esi
    1426:       0f 87 ec 00 00 00       ja     1518 <project+0x3f8>
    142c:       89 c6                   mov    %eax,%esi
    142e:       48 81 c2 00 14 00 00    add    $0x1400,%rdx
    1435:       48 83 c1 02             add    $0x2,%rcx
    1439:       c1 ee 10                shr    $0x10,%esi
    143c:       83 e6 01                and    $0x1,%esi
    143f:       8d 84 30 ff 7f 00 00    lea    0x7fff(%rax,%rsi,1),%eax
    1446:       c1 e8 10                shr    $0x10,%eax
    1449:       66 89 41 fe             mov    %ax,-0x2(%rcx)
    144d:       48 39 fa                cmp    %rdi,%rdx
    1450:       0f 85 42 ff ff ff       jne    1398 <project+0x278>
    1456:       c5 fa 10 35 a2 0b 00    vmovss 0xba2(%rip),%xmm6        # 2000 <_fini+0xa84>
    145d:       00
    145e:       45 31 e4                xor    %r12d,%r12d
    1461:       c5 f8 29 34 24          vmovaps %xmm6,(%rsp)
    1466:       c5 fa 10 35 a2 0b 00    vmovss 0xba2(%rip),%xmm6        # 2010 <_fini+0xa94>
    146d:       00
    146e:       c5 fa 11 74 24 14       vmovss %xmm6,0x14(%rsp)
    1474:       47 0f b7 b4 25 00 48    movzwl 0x4800(%r13,%r12,1),%r14d
    147b:       00 00
    147d:       43 0f b7 6c 25 00       movzwl 0x0(%r13,%r12,1),%ebp
    1483:       c1 e5 10                shl    $0x10,%ebp
    1486:       41 c1 e6 10             shl    $0x10,%r14d
    148a:       c5 f9 6e f5             vmovd  %ebp,%xmm6
    148e:       c5 c8 57 04 24          vxorps (%rsp),%xmm6,%xmm0
    1493:       e8 b8 fb ff ff          call   1050 <expf@plt>
    1498:       c5 fa 58 44 24 14       vaddss 0x14(%rsp),%xmm0,%xmm0
    149e:       c5 f9 6e f5             vmovd  %ebp,%xmm6
    14a2:       c4 c1 79 6e ee          vmovd  %r14d,%xmm5
    14a7:       c5 ca 5e c0             vdivss %xmm0,%xmm6,%xmm0
    14ab:       c5 fa 59 e5             vmulss %xmm5,%xmm0,%xmm4
    14af:       c5 f9 7e e0             vmovd  %xmm4,%eax
    14b3:       89 c2                   mov    %eax,%edx
    14b5:       81 e2 ff ff ff 7f       and    $0x7fffffff,%edx
    14bb:       81 fa 00 00 80 7f       cmp    $0x7f800000,%edx
    14c1:       77 2d                   ja     14f0 <project+0x3d0>
    14c3:       89 c2                   mov    %eax,%edx
    14c5:       c1 ea 10                shr    $0x10,%edx
    14c8:       83 e2 01                and    $0x1,%edx
    14cb:       8d 84 10 ff 7f 00 00    lea    0x7fff(%rax,%rdx,1),%eax
    14d2:       c1 e8 10                shr    $0x10,%eax
    14d5:       66 42 89 04 23          mov    %ax,(%rbx,%r12,1)
    14da:       49 83 c4 02             add    $0x2,%r12
    14de:       49 81 fc 00 48 00 00    cmp    $0x4800,%r12
    14e5:       75 8d                   jne    1474 <project+0x354>
    14e7:       e9 7a fe ff ff          jmp    1366 <project+0x246>
    14ec:       0f 1f 40 00             nopl   0x0(%rax)
    14f0:       c1 e8 10                shr    $0x10,%eax
    14f3:       83 c8 40                or     $0x40,%eax
    14f6:       66 42 89 04 23          mov    %ax,(%rbx,%r12,1)
    14fb:       49 83 c4 02             add    $0x2,%r12
    14ff:       49 81 fc 00 48 00 00    cmp    $0x4800,%r12
    1506:       0f 85 68 ff ff ff       jne    1474 <project+0x354>
    150c:       31 d2                   xor    %edx,%edx
    150e:       e9 5c fe ff ff          jmp    136f <project+0x24f>
    1513:       0f 1f 44 00 00          nopl   0x0(%rax,%rax,1)
    1518:       c1 e8 10                shr    $0x10,%eax
    151b:       48 81 c2 00 14 00 00    add    $0x1400,%rdx
    1522:       48 83 c1 02             add    $0x2,%rcx
    1526:       83 c8 40                or     $0x40,%eax
    1529:       66 89 41 fe             mov    %ax,-0x2(%rcx)
    152d:       48 39 d7                cmp    %rdx,%rdi
    1530:       0f 85 62 fe ff ff       jne    1398 <project+0x278>
    1536:       e9 1b ff ff ff          jmp    1456 <project+0x336>
    153b:       0f 1f 44 00 00          nopl   0x0(%rax,%rax,1)
    1540:       41 c1 ed 10             shr    $0x10,%r13d
    1544:       41 83 cd 40             or     $0x40,%r13d
    1548:       66 44 89 6d 00          mov    %r13w,0x0(%rbp)
    154d:       e9 fb fd ff ff          jmp    134d <project+0x22d>
    1552:       c1 e8 10                shr    $0x10,%eax
    1555:       41 89 c5                mov    %eax,%r13d
    1558:       41 83 cd 40             or     $0x40,%r13d
    155c:       45 0f b7 ed             movzwl %r13w,%r13d
    1560:       e9 88 fd ff ff          jmp    12ed <project+0x1cd>
    1565:       c1 e8 10                shr    $0x10,%eax
    1568:       89 c3                   mov    %eax,%ebx
    156a:       83 cb 40                or     $0x40,%ebx
    156d:       0f b7 db                movzwl %bx,%ebx
    1570:       e9 36 fd ff ff          jmp    12ab <project+0x18b>
    1575:       b8 01 00 00 00          mov    $0x1,%eax
    157a:       c3                      ret

Disassembly of section .fini:

000000000000157c <_fini>:
    157c:       f3 0f 1e fa             endbr64
    1580:       48 83 ec 08             sub    $0x8,%rsp
    1584:       48 83 c4 08             add    $0x8,%rsp
    1588:       c3                      ret
