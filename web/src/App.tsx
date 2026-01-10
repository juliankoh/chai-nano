import { useEffect, useState } from 'react'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { Badge } from '@/components/ui/badge'
import { MaskedPrediction } from '@/components/MaskedPrediction'
import { Embeddings } from '@/components/Embeddings'
import { initEsmWasm, type LoadingStatus } from '@/lib/esm'

function StatusBadge({ status }: { status: LoadingStatus }) {
  switch (status.state) {
    case 'idle':
      return <Badge variant="secondary">Idle</Badge>
    case 'loading-wasm':
      return <Badge variant="secondary" className="animate-pulse">Loading WASM...</Badge>
    case 'loading-model':
      return <Badge variant="secondary" className="animate-pulse">Loading {status.model}...</Badge>
    case 'ready':
      return <Badge className="bg-green-600 hover:bg-green-700">Ready</Badge>
    case 'error':
      return <Badge variant="destructive">Error: {status.message}</Badge>
  }
}

export default function App() {
  const [status, setStatus] = useState<LoadingStatus>({ state: 'idle' })

  useEffect(() => {
    initEsmWasm(setStatus).catch(console.error)
  }, [])

  return (
    <div className="min-h-screen bg-background">
      <div className="max-w-3xl mx-auto px-4 py-8">
        <header className="mb-8">
          <div className="flex items-center justify-between mb-2">
            <h1 className="text-3xl font-bold">esm.wasm</h1>
            <StatusBadge status={status} />
          </div>
          <p className="text-muted-foreground">
            ESM-2 protein language model in the browser via WebAssembly
          </p>
        </header>

        {status.state === 'ready' ? (
          <Tabs defaultValue="masked" className="w-full">
            <TabsList className="grid w-full grid-cols-2 mb-6">
              <TabsTrigger value="masked">Masked Prediction</TabsTrigger>
              <TabsTrigger value="embeddings">Embeddings</TabsTrigger>
            </TabsList>
            <TabsContent value="masked">
              <MaskedPrediction />
            </TabsContent>
            <TabsContent value="embeddings">
              <Embeddings />
            </TabsContent>
          </Tabs>
        ) : status.state === 'error' ? (
          <div className="p-6 rounded-lg bg-destructive/10 border border-destructive/20">
            <p className="text-destructive font-medium">Failed to load: {status.message}</p>
            <p className="text-sm text-muted-foreground mt-2">
              Make sure the model files are in the /models directory.
            </p>
          </div>
        ) : (
          <div className="p-6 rounded-lg bg-secondary/50 border border-border">
            <p className="text-muted-foreground">
              {status.state === 'loading-wasm' && 'Initializing WebAssembly...'}
              {status.state === 'loading-model' && `Loading ${status.model} (~32MB)...`}
              {status.state === 'idle' && 'Starting...'}
            </p>
          </div>
        )}
      </div>
    </div>
  )
}
