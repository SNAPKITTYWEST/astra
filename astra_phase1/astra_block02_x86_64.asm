; ================================================================
; ASTRA PHASE 1 — BLOCK 02
; FILE: astra_block02_x86_64.asm
; FORMAT: FASM
; ABI: Linux x86-64
; DEPENDENCIES: NONE
; PURPOSE:
;   Native checksum primitive and deterministic byte scanner.
; ================================================================

format ELF64 executable 3
entry start

segment readable executable

start:

        mov     r12, rsp

        ; argc
        mov     rax, [rsp]

        cmp     rax, 2
        jb      usage

        ; argv[1]
        mov     rdi, [rsp + 16]

        ; open(path, O_RDONLY, 0)
        mov     rax, 2
        xor     rsi, rsi
        xor     rdx, rdx
        syscall

        test    rax, rax
        js      failure

        mov     r13, rax

        xor     r14, r14
        xor     r15, r15

read_block:

        mov     rax, 0
        mov     rdi, r13
        mov     rsi, buffer
        mov     rdx, 65536
        syscall

        test    rax, rax
        js      failure_close

        jz      finished

        mov     rcx, rax
        add     r14, rax

scan_block:

        test    rcx, rcx
        jz      read_block

        movzx   rax, byte [rsi]

        ; FNV-1a 64-bit state
        xor     r15, rax
        imul    r15, 1099511628211

        inc     rsi
        dec     rcx

        jmp     scan_block

finished:

        mov     rax, 3
        mov     rdi, r13
        syscall

        ; exit success
        mov     rax, 60
        xor     rdi, rdi
        syscall

usage:

        mov     rax, 60
        mov     rdi, 2
        syscall

failure_close:

        mov     rax, 3
        mov     rdi, r13
        syscall

failure:

        mov     rax, 60
        mov     rdi, 1
        syscall


segment readable writable

buffer rb 65536
